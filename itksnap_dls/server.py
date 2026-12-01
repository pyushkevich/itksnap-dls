from typing import Callable
from fastapi import FastAPI, UploadFile, File, Request, Response, HTTPException, Form, Query
from fastapi.routing import APIRoute
from fastapi.exceptions import RequestValidationError
from importlib.metadata import version
from .session import session_manager, PREPARED_SESSION_ID
from .segment import get_model_listing, instantiate_model_wrapper
from .models.nninteractive import nnInteractiveWrapper
import SimpleITK as sitk
import base64
import numpy as np
import gzip
import time
import json
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

# API debugging
class ValidationErrorLoggingRoute(APIRoute):
    def get_route_handler(self) -> Callable:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            try:
                form = await request.form()
                print(f"Headers: {dict(request.headers)}")
                print(f"Query Params: {dict(request.query_params)}")
                print(f"Form: {form}")
                return await original_route_handler(request)
            except RequestValidationError as exc:
                body = await request.body()
                detail = {"errors": exc.errors(), "body": body.decode()}
                raise HTTPException(status_code=422, detail=detail)

        return custom_route_handler

# app.router.route_class = ValidationErrorLoggingRoute

# This is a task that creates a new segmentation session
async def create_segment_session(repo_id: str):
    t0 = time.perf_counter()
    seg = instantiate_model_wrapper(repo_id)
    t1 = time.perf_counter()
    logging.getLogger("uvicorn.info").info(
        f'New segmentation session initialized in {(t1-t0):0.2f} seconds')
    return seg    

# Create a lifestyle function
@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

# Create the app
app = FastAPI(lifespan=lifespan)

@app.get("/status")
def check_status():
    return {"status": "ok", "version": version("itksnap-dls")}

@app.get("/v2/models")
async def list_models_v2():
    """
    List available models.
    
    Return a JSON object with information about available models and their capabilities.
    """
    mlist = get_model_listing()
    return {"models": mlist}
    
@app.get("/v2/start_session/{model_id}")
async def start_session_v2(model_id: str):
    """
    Start a new segmentation session with the specified model.
    repo_id: The Huggingface repository ID of the model to use.
    """
    
    # Each session holds a model on the GPU, and clients don't always end
    # their sessions, so the least recently used ones are ended first
    session_manager.make_room()

    # Grab a hopefully existing prepared segmentation session and assign to client session
    s = await create_segment_session(model_id)
    session_id = session_manager.create_session(s)

    # Return the session id    
    return {"session_id": session_id}


@app.get("/start_session")
async def start_session():
    return await start_session_v2(model_id=nnInteractiveWrapper.ID)


def read_sitk_image(contents, metadata):
    print(f'arr_gz size: {len(contents)}, first byte: {contents[0]:d}, second byte: {contents[1]:d}')
    contents_raw = gzip.decompress(contents)
    array = np.frombuffer(contents_raw, dtype=np.float32)

    # Reshape the array
    metadata_dict = json.loads(metadata)
    if metadata_dict['components_per_pixel'] != 1:
        dim = metadata_dict['dimensions'][::-1] + [metadata_dict['components_per_pixel']]
        array = array.reshape(dim)
        sitk_image = sitk.GetImageFromArray(array, isVector=True)
    else:
        dim = metadata_dict['dimensions'][::-1]
        array = array.reshape(dim)
        sitk_image = sitk.GetImageFromArray(array, isVector=False)
    
    # Load the NIFTI image
    print(f'Received image of shape {sitk_image.GetSize()} with {sitk_image.GetNumberOfComponentsPerPixel()} components per pixel')
    
    return sitk_image
    
@app.post("/v2/upload_raw/{session_id}")    
@app.post("/upload_raw/{session_id}")
async def upload_raw(session_id: str, file: UploadFile = File(...), metadata: str = Form(...)):
    
    # Get the current segmentator session
    seg = session_manager.get_session(session_id)
    print(seg)
    print(seg.__dir__)
    if seg is None:
       return {"error": "Invalid session"}

    # Read file into memory
    contents_gzipped = await file.read()
    t0 = time.perf_counter()
    sitk_image = read_sitk_image(contents_gzipped, metadata)
    t1 = time.perf_counter()
    
    # Load NIFTI using SimpleITK
    seg.set_image(sitk_image)
    t2 = time.perf_counter()
    
    print(f'Image received\n  t[decode] = {t1-t0:0.6f}\n  t[set_image] = {t2-t1:0.6f}')

    # Store in session
    return {"message": "NIFTI file uploaded and stored in GPU memory"}        


def encode_result(seg, bbox=None, t_model=None):
    """
    Encode the session's current mask as the clients expect it (base64 of a
    gzipped int8 array). The time spent in the model and the region that
    changed (numpy order) are added for clients that want them
    """
    arr = np.where(sitk.GetArrayFromImage(seg.get_result()) > 0, 1, 0).astype(np.int8)
    arr_b64 = base64.b64encode(gzip.compress(arr.tobytes()))
    result = { "status": "success", "result": arr_b64 }
    if t_model is not None:
        result["t_model"] = t_model
    if bbox is not None:
        result["bbox"] = [[int(a), int(b)] for a, b in bbox]
    return result


# The prompts sent to restore_state, in the order they were made
class PointPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["point"]
    point: Annotated[list[int], Field(min_length=3, max_length=3)]
    fg: bool

class VolumePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["scribble", "lasso"]
    file: str  # the form field with the volume
    fg: bool

RestorePrompts = TypeAdapter(list[Annotated[Union[PointPrompt, VolumePrompt], Field(discriminator="type")]])


@app.post("/v2/restore_state/{session_id}")
async def handle_restore_state(session_id: str, request: Request):
    """
    Put the session in the state it had after some interactions on the
    current object, so that a client can undo and redo on the server. The
    multipart form has the mask after those interactions ("file", encoded like
    an image), "metadata", and "prompts": a JSON list, in the order they were
    made, of {"type": "point", "point": [x, y, z], "fg": bool} or
    {"type": "scribble" | "lasso", "file": <name of a form field with the
    volume, encoded like an image>, "fg": bool}. With no prompts, the session
    starts a new object from the mask
    """
    seg = session_manager.get_session(session_id)
    if seg is None:
       return {"error": "Invalid session"}
    if not getattr(seg, 'SUPPORTS_RESTORE', False):
       return {"error": "This model does not support restore_state"}

    form = await request.form()
    for field in ("file", "metadata", "prompts"):
        if field not in form:
            return {"error": f"The form has no {field} field"}
    try:
        prompt_list = RestorePrompts.validate_json(form["prompts"])
    except ValidationError as e:
        return {"error": f"Invalid prompts: {e.errors(include_url=False)}"}

    try:
        metadata = form["metadata"]
        mask = sitk.GetArrayFromImage(read_sitk_image(await form["file"].read(), metadata)) > 0
        prompts = []
        for p in prompt_list:
            if isinstance(p, PointPrompt):
                prompts.append(("point", p.point, p.fg))
            else:
                if p.file not in form:
                    return {"error": f"The form has no {p.file} field for a {p.type} prompt"}
                prompts.append((p.type, read_sitk_image(await form[p.file].read(), metadata), p.fg))

        t0 = time.perf_counter()
        seg.restore_state(mask, prompts)
        t = time.perf_counter() - t0
    except ValueError as e:
        # For example, a mask or a volume that doesn't match the image
        return {"error": f"Could not restore the state: {e}"}

    print(f'Restored state: {int(mask.sum())} voxels, {len(prompts)} prompts, {t:.3f} s')
    return { "status": "success", "t_model": t }


@app.get("/v2/process_point_interaction/{session_id}")
def handle_point_interaction(
    session_id: str, 
    point: list[int] = Query(...), 
    foreground: bool = False):
    
    # Get the current segmentator session
    seg = session_manager.get_session(session_id)
    if seg is None:
       return {"error": "Invalid session"}
   
    print(f'Processing point interaction at {point}, foreground={foreground}')
   
    # Handle the interaction
    t0 = time.perf_counter()
    bbox = seg.add_point_interaction(point, include_interaction=foreground)
    t1 = time.perf_counter()
    print(f'handle_point_interaction: t[model] = {t1-t0:.6f}')
    return encode_result(seg, bbox, t1 - t0)


@app.get("/process_point_interaction/{session_id}")
def handle_point_interaction_legacy(session_id: str, x: int, y: int, z: int, foreground: bool = False):
    return handle_point_interaction(session_id, [x, y, z], foreground)
    

@app.post("/process_scribble_interaction/{session_id}")
async def handle_scribble_interaction(session_id: str, 
                                      file: UploadFile = File(...), 
                                      metadata: str = Form(...), 
                                      foreground: bool = False):
    
    # Get the current segmentator session
    seg = session_manager.get_session(session_id)
    if seg is None:
       return {"error": "Invalid session"}
   
    # Read squiggle image into memory
    contents_gzipped = await file.read()
    sitk_image = read_sitk_image(contents_gzipped, metadata)

    # Handle the interaction
    t0 = time.perf_counter()
    bbox = seg.add_scribble_interaction(sitk_image, include_interaction=foreground)
    t1 = time.perf_counter()
    print(f'handle_scribble_interaction: t[model] = {t1-t0:.6f}')
    return encode_result(seg, bbox, t1 - t0)
    
@app.post("/process_lasso_interaction/{session_id}")
async def handle_lasso_interaction(session_id: str, 
                                      file: UploadFile = File(...), 
                                      metadata: str = Form(...), 
                                      foreground: bool = False):
    
    # Get the current segmentator session
    seg = session_manager.get_session(session_id)
    if seg is None:
       return {"error": "Invalid session"}
   
    # Read squiggle image into memory
    contents_gzipped = await file.read()
    sitk_image = read_sitk_image(contents_gzipped, metadata)

    # Handle the interaction
    t0 = time.perf_counter()
    bbox = seg.add_lasso_interaction(sitk_image, include_interaction=foreground)
    t1 = time.perf_counter()
    print(f'handle_lasso_interaction: t[model] = {t1-t0:.6f}')
    return encode_result(seg, bbox, t1 - t0)
    

@app.get("/v2/reset_interactions/{session_id}")
@app.get("/reset_interactions/{session_id}")
def handle_reset_interactions(session_id: str):
    
    # Get the current segmentator session
    seg = session_manager.get_session(session_id)
    if seg is None:
       return {"error": "Invalid session"}
   
    # Handle the interaction
    seg.reset_interactions()
    
    # Base64 encode the segmentation result
    return { "status": "success" }
    
    
@app.get("/v2/end_session/{session_id}")
@app.get("/end_session/{session_id}")
def end_session(session_id: str):
    success = session_manager.delete_session(session_id)
    return {"message": "Session ended" if success else "Invalid session"}
