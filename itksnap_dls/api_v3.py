"""
The v3 API. Compared to v2, masks travel as runs within their bounding box (see
masks.py), routes are organized around the session, actions that change
something are POST, and errors are reported with HTTP status codes and
FastAPI's usual {"detail": ...} body:

- 404 if the session doesn't exist (e.g., it was ended to make room for
  another one), so that the client can start a new one;
- 400 if the request can't be carried out, e.g., a mask that is not inside the
  image, or an interaction the model doesn't support;
- 422 if the request is malformed (checked by FastAPI).

Successful requests return 200 with a JSON body.
"""
import base64
import gzip
import json
import time
from typing import Annotated, Literal, Union

import numpy as np
import SimpleITK as sitk
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .masks import decode_mask, encode_mask
from .segment import get_model_listing, instantiate_model_wrapper
from .session import session_manager

router = APIRouter(prefix="/v3")


def get_session(session_id: str):
    """The session's model, or a 404 if there is no such session"""
    seg = session_manager.get_session(session_id)
    if seg is None:
        raise HTTPException(status_code=404, detail="Invalid session")
    return seg


def get_image(seg) -> sitk.Image:
    """The image of a session, or a 400 if none was uploaded yet"""
    image = getattr(seg, "image", None)
    if image is None:
        raise HTTPException(status_code=400, detail="No image has been uploaded for this session")
    return image


def check_interaction(seg, kind: str):
    if kind not in seg.INTERACTIONS:
        raise HTTPException(status_code=400, detail=f"Model {seg.ID} does not support {kind} interactions")


def read_image(contents: bytes, metadata: str) -> sitk.Image:
    """
    Read an image sent by the client: gzipped raw voxels, x fastest, with a JSON
    metadata field that gives the dimensions (in x, y, z order), the number of
    components per voxel and their type (numpy names, e.g., "float32")
    """
    try:
        md = json.loads(metadata)
        dtype = np.dtype(md.get("component_type", "float32")).newbyteorder("<")
        array = np.frombuffer(gzip.decompress(contents), dtype=dtype)
        dim = md["dimensions"][::-1]
        ncomp = md.get("components_per_pixel", 1)
        if ncomp != 1:
            return sitk.GetImageFromArray(array.reshape(dim + [ncomp]), isVector=True)
        return sitk.GetImageFromArray(array.reshape(dim), isVector=False)
    except (ValueError, KeyError, TypeError, OSError, EOFError) as e:
        raise HTTPException(status_code=400, detail=f"The image could not be read: {e}")


def read_mask(seg, data: bytes) -> sitk.Image:
    """Read a mask sent by the client onto the grid of the session's image"""
    image = get_image(seg)
    try:
        arr = decode_mask(data, sitk.GetArrayViewFromImage(image).shape[:image.GetDimension()])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    mask = sitk.GetImageFromArray(arr.astype(np.uint8))
    mask.CopyInformation(image)
    return mask


def result(seg, bbox, t_model):
    """
    The reply to an interaction: the session's mask (encoded as runs, in
    base64), the time spent in the model, and, if the model reports it, the
    box that changed (in ITK order, like the mask's box)
    """
    arr = sitk.GetArrayFromImage(seg.get_result())
    reply = {"mask": base64.b64encode(encode_mask(arr)).decode("ascii"), "t_model": t_model}
    if bbox is not None:
        # The model gives [start, end) for each axis, in numpy order
        bbox = [[int(a), int(b)] for a, b in bbox][::-1]
        reply["changed_box"] = {"index": [a for a, _ in bbox], "size": [b - a for a, b in bbox]}
    return reply


def run_model(f, *args):
    """Run an interaction, reporting the model's ValueErrors as a 400"""
    t0 = time.perf_counter()
    try:
        bbox = f(*args)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return bbox, time.perf_counter() - t0


@router.get("/models")
def list_models():
    """The models the server offers, and what each one can do"""
    return {"models": get_model_listing()}


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str


@router.post("/sessions")
def start_session(req: SessionRequest):
    """
    Start a session with a model. Each session holds a model on the GPU, so
    the least recently used sessions are ended first if there are too many
    """
    session_manager.make_room()
    try:
        t0 = time.perf_counter()
        seg = instantiate_model_wrapper(req.model)
        print(f'New {req.model} session initialized in {time.perf_counter() - t0:0.2f} seconds')
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": session_manager.create_session(seg)}


@router.delete("/sessions/{session_id}")
def end_session(session_id: str):
    """End a session and free its memory"""
    if not session_manager.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Invalid session")
    return {}


@router.post("/sessions/{session_id}/image")
async def set_image(session_id: str, file: UploadFile = File(...), metadata: str = Form(...)):
    """
    Upload the image to segment (see read_image), which also starts a new
    object. For a 2D model, this is the slice to segment
    """
    seg = get_session(session_id)
    t0 = time.perf_counter()
    image = read_image(await file.read(), metadata)
    t1 = time.perf_counter()
    try:
        seg.set_image(image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    seg.image = image
    t2 = time.perf_counter()
    print(f'Image of size {image.GetSize()} received\n  t[decode] = {t1-t0:0.6f}\n  t[set_image] = {t2-t1:0.6f}')
    return {}


class PointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    point: Annotated[list[int], Field(min_length=2, max_length=3)]
    foreground: bool


@router.post("/sessions/{session_id}/point")
def point_interaction(session_id: str, req: PointRequest):
    """A click at a voxel (x, y, z for a 3D model, x, y for a 2D one)"""
    seg = get_session(session_id)
    check_interaction(seg, "point")
    image = get_image(seg)
    if len(req.point) != image.GetDimension():
        raise HTTPException(status_code=400, detail=f"A point must have {image.GetDimension()} coordinates")
    bbox, t = run_model(seg.add_point_interaction, req.point, req.foreground)
    print(f'Point interaction at {req.point}, foreground={req.foreground}: t[model] = {t:.6f}')
    return result(seg, bbox, t)


async def mask_interaction(session_id: str, kind: str, mask: UploadFile, foreground: bool):
    seg = get_session(session_id)
    check_interaction(seg, kind)
    m = read_mask(seg, await mask.read())
    f = seg.add_scribble_interaction if kind == "scribble" else seg.add_lasso_interaction
    bbox, t = run_model(f, m, foreground)
    print(f'{kind.capitalize()} interaction, foreground={foreground}: t[model] = {t:.6f}')
    return result(seg, bbox, t)


@router.post("/sessions/{session_id}/scribble")
async def scribble_interaction(session_id: str, mask: UploadFile = File(...), foreground: bool = Form(...)):
    """A scribble: the voxels the brush went over, as a mask"""
    return await mask_interaction(session_id, "scribble", mask, foreground)


@router.post("/sessions/{session_id}/lasso")
async def lasso_interaction(session_id: str, mask: UploadFile = File(...), foreground: bool = Form(...)):
    """A lasso: the voxels inside it, as a mask"""
    return await mask_interaction(session_id, "lasso", mask, foreground)


@router.post("/sessions/{session_id}/reset")
def reset(session_id: str):
    """Forget the interactions and start a new object, keeping the image"""
    get_session(session_id).reset_interactions()
    return {}


# The prompts sent to restore, in the order they were made
class PointPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["point"]
    point: Annotated[list[int], Field(min_length=2, max_length=3)]
    foreground: bool


class MaskPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["scribble", "lasso"]
    mask: str  # the form field with the mask
    foreground: bool


RestorePrompts = TypeAdapter(list[Annotated[Union[PointPrompt, MaskPrompt], Field(discriminator="type")]])


@router.post("/sessions/{session_id}/restore")
async def restore(session_id: str, request: Request):
    """
    Put the session in the state it had after some interactions on the current
    object, so that a client can undo and redo on the server. The multipart
    form has the mask after those interactions ("mask"), and "prompts": a JSON
    list, in the order they were made, of {"type": "point", "point": [x, y, z],
    "foreground": bool} or {"type": "scribble" | "lasso", "mask": <name of a
    form field with the mask>, "foreground": bool}. With no prompts, the
    session starts a new object from the mask
    """
    seg = get_session(session_id)
    if not getattr(seg, "SUPPORTS_RESTORE", False):
        raise HTTPException(status_code=400, detail=f"Model {seg.ID} does not support restore")

    form = await request.form()
    for field in ("mask", "prompts"):
        if field not in form:
            raise HTTPException(status_code=400, detail=f"The form has no {field} field")
    try:
        prompt_list = RestorePrompts.validate_json(form["prompts"])
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=f"Invalid prompts: {e.errors(include_url=False)}")

    data = await form["mask"].read()
    n_bytes = len(data)
    mask = sitk.GetArrayFromImage(read_mask(seg, data)) > 0
    prompts = []
    for p in prompt_list:
        if isinstance(p, PointPrompt):
            prompts.append(("point", p.point, p.foreground))
        else:
            if p.mask not in form:
                raise HTTPException(status_code=400, detail=f"The form has no {p.mask} field for a {p.type} prompt")
            data = await form[p.mask].read()
            n_bytes += len(data)
            prompts.append((p.type, read_mask(seg, data), p.foreground))

    t0 = time.perf_counter()
    try:
        seg.restore_state(mask, prompts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Could not restore the state: {e}")
    t = time.perf_counter() - t0
    print(f'Restored state: {int(mask.sum())} voxels, {len(prompts)} prompts, {n_bytes} bytes of masks, {t:.3f} s')
    return {"t_model": t}
