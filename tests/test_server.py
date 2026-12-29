"""
Tests of the server with the mock models (no GPU or model download needed):

    pip install -e .[test] && pytest

The last tests use the real nnInteractive model: restore_state must put a
session back exactly where it was, and scribbles and lassos sent as boxes must
give what whole masks give. They download the model and are slow without a GPU,
so they only run with ITKSNAP_DLS_TEST_REAL=1 (ITKSNAP_DLS_TEST_MODEL picks the
model, e.g., nnInteractive_v1.0).
"""
import base64
import gzip
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from itksnap_dls import config
from itksnap_dls.masks import BoxMask, decode_mask, encode_mask
from itksnap_dls.models.nninteractive import nnInteractiveWrapper
from itksnap_dls.server import app
from itksnap_dls.session import session_manager

DIMS = [24, 20, 12]  # x, y, z


@pytest.fixture
def client():
    config.global_config.mock_models = True
    session_manager.sessions.clear()
    session_manager.max_sessions = 3
    yield TestClient(app)
    session_manager.sessions.clear()


def volume(arr_zyx):
    """Encode an image like ITK-SNAP does: gzipped float32, x fastest"""
    return gzip.compress(np.asarray(arr_zyx, np.float32).tobytes())


def metadata():
    return json.dumps({"dimensions": DIMS, "components_per_pixel": 1})


def mask_of(result):
    """The mask in a v2 reply: base64 of gzipped int8, one per voxel"""
    raw = gzip.decompress(base64.b64decode(result["result"]))
    return np.frombuffer(raw, np.int8).reshape(DIMS[::-1]) > 0


def start(client, model="nnInteractive", dims=DIMS):
    """Start a v3 session and upload a noise image to it"""
    r = client.post("/v3/sessions", json={"model": model})
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    img = np.random.default_rng(0).normal(100, 10, dims[::-1])
    md = json.dumps({"dimensions": dims, "components_per_pixel": 1, "component_type": "float32"})
    r = client.post(f"/v3/sessions/{sid}/image", files={"file": ("i.gz", volume(img))}, data={"metadata": md})
    assert r.status_code == 200, r.text
    return sid


def point(client, sid, p, fg=True):
    return client.post(f"/v3/sessions/{sid}/point", json={"point": p, "foreground": fg})


def stroke(client, sid, kind, arr, fg=True):
    return client.post(f"/v3/sessions/{sid}/{kind}", files={"mask": ("m.gz", encode_mask(arr))},
                       data={"foreground": str(fg).lower()})


def mask3(r, dims=DIMS):
    """The mask in a v3 reply"""
    assert r.status_code == 200, r.text
    return decode_mask(base64.b64decode(r.json()["mask"]), dims[::-1])


def restore(client, sid, mask, prompts, masks=None):
    files = {"mask": ("m.gz", encode_mask(mask))}
    for name, m in (masks or {}).items():
        files[name] = (f"{name}.gz", encode_mask(m))
    return client.post(f"/v3/sessions/{sid}/restore", files=files, data={"prompts": json.dumps(prompts)})


def test_status_lists_the_api_versions(client):
    r = client.get("/status").json()
    assert r["status"] == "ok" and r["api_versions"] == [2, 3]


def test_models_say_which_support_restore(client):
    models = {m["id"]: m for m in client.get("/v3/models").json()["models"]}
    assert models["nnInteractive"]["restore_state"] is True
    assert models["SAM2"]["restore_state"] is False


def test_v2_models_dont_offer_restore(client):
    # Restore is only in v3, so a v2 client must not be told it can restore
    for m in client.get("/v2/models").json()["models"]:
        assert "restore_state" not in m and "info" not in m


def test_models_come_with_an_information_card(client, monkeypatch):
    def cards():
        return {m["id"]: m["info"] for m in client.get("/v3/models").json()["models"]}
    nni, sam = cards()["nnInteractive"], cards()["SAM2"]
    assert set(nni) == set(sam) == {"name", "version", "url", "citation", "license"}
    assert nni["name"] == "nnInteractive" and nni["version"] == "v2.0" and nni["license"] == "CC BY-NC-SA 4.0"
    assert nni["url"].startswith("https://") and "arxiv.org/abs/2503.08373" in nni["citation"]
    assert sam["name"] == "SAM 2" and sam["version"] == "2.1-hiera-large"
    # The version is that of the weights the server was told to use
    monkeypatch.setattr(config.global_config, "nninteractive_model", "nnInteractive_v1.0")
    assert cards()["nnInteractive"]["version"] == "v1.0"


def test_a_card_only_has_what_is_known():
    from itksnap_dls.models.base import ModelWrapper

    class Bare(ModelWrapper):
        ID = "Bare"

    assert Bare.info() == {"name": "Bare"}


def test_sessions_have_their_own_ids(client):
    ids = {client.post("/v3/sessions", json={"model": "nnInteractive"}).json()["session_id"] for _ in range(3)}
    assert len(ids) == 3


def test_least_recently_used_sessions_are_ended(client):
    a, b, c = (start(client) for _ in range(3))
    point(client, a, [5, 5, 5])  # a is now used more recently than b
    d = start(client)
    r = point(client, b, [5, 5, 5])
    assert r.status_code == 404 and r.json()["detail"] == "Invalid session", "b was the least recently used"
    for s in (a, c, d):
        assert point(client, s, [5, 5, 5]).status_code == 200


def test_ended_sessions_are_gone(client):
    sid = start(client)
    assert client.delete(f"/v3/sessions/{sid}").status_code == 200
    assert point(client, sid, [5, 5, 5]).status_code == 404
    assert client.delete(f"/v3/sessions/{sid}").status_code == 404


def test_a_point_gives_a_mask_around_it(client):
    sid = start(client)
    m = mask3(point(client, sid, [6, 7, 8]))
    assert m[8, 7, 6] and m.sum() > 1
    assert not mask3(point(client, sid, [6, 7, 8], fg=False))[8, 7, 6]


def test_2d_models_take_2d_points_and_give_2d_masks(client):
    dims = [24, 20]
    sid = start(client, "SAM2", dims)
    m = mask3(point(client, sid, [6, 7]), dims)
    assert m.shape == (20, 24) and m[7, 6]
    assert point(client, sid, [6, 7, 1]).status_code == 400


def test_scribbles_and_lassos(client):
    sid = start(client)
    s = np.zeros(DIMS[::-1], bool)
    s[6, 5:15, 5] = True
    m = mask3(stroke(client, sid, "scribble", s))
    assert m[s].all() and m.sum() > s.sum(), "the mock dilates scribbles"
    lasso = np.zeros(DIMS[::-1], bool)
    lasso[3, 2:6, 2:6] = True
    m = mask3(stroke(client, sid, "lasso", lasso))
    assert m[lasso].all()
    m = mask3(stroke(client, sid, "lasso", lasso, fg=False))
    assert not m[lasso].any()


def test_reset_starts_a_new_object(client):
    sid = start(client)
    point(client, sid, [6, 7, 8])
    assert client.post(f"/v3/sessions/{sid}/reset").status_code == 200
    m = mask3(point(client, sid, [18, 14, 3]))
    assert not m[8, 7, 6]


def test_request_errors(client):
    # An unknown model, an interaction before the image, and one the model
    # can't do
    assert client.post("/v3/sessions", json={"model": "nothing"}).status_code == 400
    sid = client.post("/v3/sessions", json={"model": "nnInteractive"}).json()["session_id"]
    r = point(client, sid, [1, 2, 3])
    assert r.status_code == 400 and "No image" in r.json()["detail"]
    sam = start(client, "SAM2", [24, 20])
    r = stroke(client, sam, "lasso", np.ones((20, 24), bool))
    assert r.status_code == 400 and "does not support lasso" in r.json()["detail"]

    # A mask that isn't inside the image, and requests that are malformed
    sid = start(client)
    r = stroke(client, sid, "lasso", np.ones((DIMS[2] + 1, 2, 2), bool))
    assert r.status_code == 400 and "not inside the image" in r.json()["detail"]
    assert client.post(f"/v3/sessions/{sid}/point", json={"point": [1, 2, 3]}).status_code == 422
    assert client.post(f"/v3/sessions/{sid}/point", json={"point": [1], "foreground": True}).status_code == 422


def test_restore_starts_from_the_mask(client):
    sid = start(client)
    first = mask3(point(client, sid, [6, 6, 6]))
    assert first.any()

    # Restore a different mask: the next point adds to it, not to the first
    other = np.zeros(DIMS[::-1], bool)
    other[2:5, 12:16, 15:20] = True
    r = restore(client, sid, other, [{"type": "point", "point": [6, 6, 6], "foreground": True}])
    assert r.status_code == 200 and "t_model" in r.json()
    after = mask3(point(client, sid, [18, 14, 3]))
    assert after[other].all(), "the restored mask is kept"
    assert not after[first & ~other].any(), "the earlier result is gone"


def test_restore_takes_scribbles_and_lassos(client):
    sid = start(client)
    s = np.zeros(DIMS[::-1], bool)
    s[6, 5:15, 5] = True
    prompts = [{"type": "scribble", "mask": "s0", "foreground": True},
               {"type": "lasso", "mask": "s1", "foreground": False},
               {"type": "point", "point": [3, 3, 3], "foreground": True}]
    r = restore(client, sid, np.zeros(DIMS[::-1]), prompts, {"s0": s, "s1": s})
    assert r.status_code == 200, r.text


def test_restore_errors(client):
    empty = np.zeros(DIMS[::-1])
    sid = start(client, "SAM2")
    r = restore(client, sid, empty, [])
    assert r.status_code == 400 and "does not support restore" in r.json()["detail"]
    assert restore(client, "no-such-session", empty, []).status_code == 404


@pytest.mark.parametrize("prompts", [
    [{"type": "box", "foreground": True}],                                    # unknown type
    [{"type": "point", "point": [1, 2, 3]}],                                  # no foreground
    [{"type": "point", "point": [1], "foreground": True}],                    # not enough numbers
    [{"type": "point", "point": [1, 2, 3], "foreground": True, "x": 1}],      # an unknown key
    [{"type": "scribble", "foreground": True}],                               # no mask field name
    [{"type": "point", "point": [1, 2, 3], "fg": True}],                      # the v2 name
    {"type": "point", "point": [1, 2, 3], "foreground": True},                # not a list
])
def test_restore_checks_the_prompts(client, prompts):
    sid = start(client)
    r = restore(client, sid, np.zeros(DIMS[::-1]), prompts)
    assert r.status_code == 422 and r.json()["detail"].startswith("Invalid prompts")


def test_restore_checks_the_form(client):
    sid = start(client)
    empty = np.zeros(DIMS[::-1])
    r = restore(client, sid, empty, [{"type": "lasso", "mask": "nowhere", "foreground": False}])
    assert r.status_code == 400 and r.json()["detail"] == "The form has no nowhere field for a lasso prompt"
    r = client.post(f"/v3/sessions/{sid}/restore", files={"mask": ("m.gz", encode_mask(empty))})
    assert r.status_code == 400 and r.json()["detail"] == "The form has no prompts field"
    r = restore(client, sid, np.ones([DIMS[2] + 1, 4, 4]), [])  # a mask that doesn't fit the image
    assert r.status_code == 400 and "not inside the image" in r.json()["detail"]


def test_v2_routes_still_work_as_before(client):
    """Released versions of ITK-SNAP use the v2 and older routes, with masks as
    whole volumes (gzipped float32 in, base64 gzipped int8 out)"""
    sid = client.get("/v2/start_session/nnInteractive").json()["session_id"]
    img = np.random.default_rng(0).normal(100, 10, DIMS[::-1])
    r = client.post(f"/upload_raw/{sid}", files={"file": ("i.gz", volume(img))}, data={"metadata": metadata()})
    assert "error" not in r.json()
    r = client.get(f"/v2/process_point_interaction/{sid}?point=6&point=7&point=8&foreground=true").json()
    assert r["status"] == "success" and mask_of(r)[8, 7, 6]
    lasso = np.zeros(DIMS[::-1])
    lasso[3, 2:6, 2:6] = 1
    r = client.post(f"/process_lasso_interaction/{sid}?foreground=true",
                    files={"file": ("l.gz", volume(lasso))}, data={"metadata": metadata()}).json()
    assert mask_of(r)[lasso > 0].all()
    assert client.get("/v2/process_point_interaction/nothing?point=1&point=2&point=3").json() == {"error": "Invalid session"}
    assert client.get(f"/v2/reset_interactions/{sid}").json()["status"] == "success"
    assert client.get(f"/v2/end_session/{sid}").json()["message"] == "Session ended"


def test_insecure_mode_survives_changed_huggingface_internals(monkeypatch, capsys):
    """With -k, the client for model downloads is built from huggingface_hub
    internals; if they are gone in some version, we warn instead of failing"""
    import huggingface_hub as hf
    if not hasattr(hf, "set_client_factory"):
        pytest.skip("this huggingface_hub uses configure_http_backend")
    from huggingface_hub.utils import _http
    monkeypatch.setattr(config.global_config, "https_verify", False)
    monkeypatch.delattr(_http, "hf_request_event_hook")
    set_factory = []
    monkeypatch.setattr(hf, "set_client_factory", lambda f: set_factory.append(f))
    config.config_hf_backend()
    assert not set_factory
    assert "can't be turned off" in capsys.readouterr().out


class FakeNNInteractiveSession:
    """Keeps what the wrapper gives to nnInteractive"""
    def __init__(self):
        self.calls = []

    def add_scribble_interaction(self, image, **kwargs):
        self.calls.append(("scribble", image, kwargs))

    def add_lasso_interaction(self, image, **kwargs):
        self.calls.append(("lasso", image, kwargs))


def test_nninteractive_gets_scribbles_and_lassos_as_boxes():
    import torch
    seg = nnInteractiveWrapper.__new__(nnInteractiveWrapper)
    seg.session = FakeNNInteractiveSession()
    seg.target_tensor = torch.zeros((12, 20, 24), dtype=torch.uint8)
    m = np.zeros((12, 20, 24), bool)
    m[3, 2:6, 7:9] = True
    seg.add_scribble_interaction(BoxMask.from_array(m), True)
    seg.add_lasso_interaction(BoxMask.from_array(m), False, run_prediction=False)
    seg.add_scribble_interaction(BoxMask.from_array(np.zeros_like(m)), True)
    (k1, a1, kw1), (k2, a2, kw2), (k3, a3, kw3) = seg.session.calls
    assert (k1, k2) == ("scribble", "lasso")
    assert a1.shape == (1, 4, 2) and a1.dtype == np.uint8 and a1.all()
    assert kw1 == {"include_interaction": True, "run_prediction": True, "interaction_bbox": [[3, 4], [2, 6], [7, 9]]}
    assert kw2 == {"include_interaction": False, "run_prediction": False, "interaction_bbox": [[3, 4], [2, 6], [7, 9]]}
    # An empty mask is still a prompt, with a box of one voxel that is off
    assert a3.shape == (1, 1, 1) and not a3.any() and kw3["interaction_bbox"] == [[0, 1]] * 3
    with pytest.raises(ValueError, match="does not match image shape"):
        seg.add_lasso_interaction(BoxMask.from_array(np.ones((2, 2, 2))), True)


def test_the_server_can_be_told_which_nninteractive_model_to_use(monkeypatch):
    from itksnap_dls.__main__ import get_args
    monkeypatch.setattr("sys.argv", ["itksnap_dls"])
    assert get_args().nninteractive_model is None and nnInteractiveWrapper.HF_MODEL_NAME == "nnInteractive_v2.0"
    monkeypatch.setattr("sys.argv", ["itksnap_dls", "--nninteractive-model", "nnInteractive_v1.0"])
    assert get_args().nninteractive_model == "nnInteractive_v1.0"


real_model = pytest.mark.skipif(os.environ.get("ITKSNAP_DLS_TEST_REAL") != "1",
                                reason="needs ITKSNAP_DLS_TEST_REAL=1 and the model (slow without a GPU)")


def real_model_image():
    """Use the real model, and make an image of three bright balls in noise"""
    import SimpleITK as sitk
    import torch
    config.global_config.mock_models = False
    config.global_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.global_config.hf_models_path = os.environ.get("ITKSNAP_DLS_MODELS_PATH")
    config.global_config.nninteractive_model = os.environ.get("ITKSNAP_DLS_TEST_MODEL")

    zz, yy, xx = np.mgrid[:48, :96, :96]
    img = np.random.default_rng(1).normal(100, 10, zz.shape).astype(np.float32)
    for c, r in [((24, 30, 30), 8), ((20, 60, 40), 6), ((28, 50, 70), 9)]:
        img[(zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r] += 120
    return sitk.GetImageFromArray(img)


@real_model
def test_restore_state_is_exact_with_the_real_model():
    import SimpleITK as sitk
    sitk_img = real_model_image()
    prompts = [([30, 30, 24], True), ([40, 60, 20], True), ([36, 30, 24], False), ([70, 50, 28], True)]

    def run(seg, ps):
        out = []
        for p, fg in ps:
            seg.add_point_interaction(p, fg)
            out.append(sitk.GetArrayFromImage(seg.get_result()) > 0)
        return out

    a = nnInteractiveWrapper()
    a.set_image(sitk_img)
    original = run(a, prompts)

    # A new session, put back to the state after three prompts, then the fourth
    b = nnInteractiveWrapper()
    b.set_image(sitk_img)
    b.restore_state(original[2], [("point", p, fg) for p, fg in prompts[:3]])
    again = run(b, prompts[3:])[0]
    assert (again == original[3]).all()


@real_model
def test_boxes_give_what_whole_masks_give_with_the_real_model():
    import SimpleITK as sitk
    sitk_img = real_model_image()

    # A scribble across the first ball, a lasso around the second, and a
    # scribble that takes a bit of the first ball away
    shape = sitk.GetArrayViewFromImage(sitk_img).shape
    scribble, lasso, erase = (np.zeros(shape, np.uint8) for _ in range(3))
    scribble[24, 30, 25:36] = 1
    lasso[20, 55:66, 35:46] = 1
    erase[24, 26:35, 36] = 1
    prompts = [("scribble", scribble, True), ("lasso", lasso, True), ("scribble", erase, False)]

    def run(add):
        seg = nnInteractiveWrapper()
        seg.set_image(sitk_img)
        out = []
        for kind, m, fg in prompts:
            add(seg, kind, m, fg)
            out.append(sitk.GetArrayFromImage(seg.get_result()) > 0)
        return out

    def add_box(seg, kind, m, fg):
        f = seg.add_scribble_interaction if kind == "scribble" else seg.add_lasso_interaction
        f(BoxMask.from_array(m), fg)

    def add_whole(seg, kind, m, fg):
        f = seg.session.add_scribble_interaction if kind == "scribble" else seg.session.add_lasso_interaction
        f(m, include_interaction=fg)

    boxes, whole = run(add_box), run(add_whole)
    assert boxes[0].any() and (boxes[1] != boxes[0]).any() and (boxes[2] != boxes[1]).any()
    for a, b in zip(boxes, whole):
        assert (a == b).all()
