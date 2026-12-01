"""
Tests of the server with the mock models (no GPU or model download needed):

    pip install -e .[test] && pytest

The last test checks, with the real nnInteractive model, that restore_state
puts a session back exactly where it was. It needs a GPU and downloads the
model, so it only runs with ITKSNAP_DLS_TEST_REAL=1.
"""
import base64
import gzip
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from itksnap_dls import config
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
    """Encode a volume like ITK-SNAP does: gzipped float32, x fastest"""
    return gzip.compress(np.asarray(arr_zyx, np.float32).tobytes())


def metadata():
    return json.dumps({"dimensions": DIMS, "components_per_pixel": 1})


def mask_of(result):
    raw = gzip.decompress(base64.b64decode(result["result"]))
    return np.frombuffer(raw, np.int8).reshape(DIMS[::-1]) > 0


def start(client, model="nnInteractive"):
    sid = client.get(f"/v2/start_session/{model}").json()["session_id"]
    img = np.random.default_rng(0).normal(100, 10, DIMS[::-1])
    r = client.post(f"/v2/upload_raw/{sid}", files={"file": ("i.gz", volume(img))}, data={"metadata": metadata()})
    assert "error" not in r.json()
    return sid


def point(client, sid, p, fg=True):
    q = "&".join(f"point={v}" for v in p)
    return client.get(f"/v2/process_point_interaction/{sid}?{q}&foreground={str(fg).lower()}").json()


def restore(client, sid, mask, prompts, volumes=None):
    files = {"file": ("m.gz", volume(mask))}
    for name, v in (volumes or {}).items():
        files[name] = (f"{name}.gz", volume(v))
    return client.post(f"/v2/restore_state/{sid}", files=files,
                       data={"metadata": metadata(), "prompts": json.dumps(prompts)}).json()


def test_models_say_which_support_restore(client):
    models = {m["id"]: m for m in client.get("/v2/models").json()["models"]}
    assert models["nnInteractive"]["restore_state"] is True
    assert models["SAM2"]["restore_state"] is False


def test_sessions_have_their_own_ids(client):
    ids = {client.get("/v2/start_session/nnInteractive").json()["session_id"] for _ in range(3)}
    assert len(ids) == 3


def test_least_recently_used_sessions_are_ended(client):
    a, b, c = (start(client) for _ in range(3))
    point(client, a, [5, 5, 5])  # a is now used more recently than b
    d = start(client)
    assert "error" in point(client, b, [5, 5, 5]), "b was the least recently used"
    for s in (a, c, d):
        assert "error" not in point(client, s, [5, 5, 5])


def test_restore_state_starts_from_the_mask(client):
    sid = start(client)
    first = mask_of(point(client, sid, [6, 6, 6]))
    assert first.any()

    # Restore a different mask: the next point adds to it, not to the first
    other = np.zeros(DIMS[::-1], bool)
    other[2:5, 12:16, 15:20] = True
    r = restore(client, sid, other, [{"type": "point", "point": [6, 6, 6], "fg": True}])
    assert r["status"] == "success" and "t_model" in r
    after = mask_of(point(client, sid, [18, 14, 3]))
    assert after[other].all(), "the restored mask is kept"
    assert not after[first & ~other].any(), "the earlier result is gone"


def test_restore_state_takes_scribbles_and_lassos(client):
    sid = start(client)
    s = np.zeros(DIMS[::-1])
    s[6, 5:15, 5] = 1
    prompts = [{"type": "scribble", "file": "s0", "fg": True}, {"type": "lasso", "file": "s1", "fg": False},
               {"type": "point", "point": [3, 3, 3], "fg": True}]
    r = restore(client, sid, np.zeros(DIMS[::-1]), prompts, {"s0": s, "s1": s})
    assert r["status"] == "success"


def test_restore_state_errors(client):
    empty = np.zeros(DIMS[::-1])
    sid = start(client, "SAM2")
    assert "does not support" in restore(client, sid, empty, [])["error"]
    assert restore(client, "no-such-session", empty, [])["error"] == "Invalid session"


@pytest.mark.parametrize("prompts", [
    [{"type": "box", "fg": True}],                                 # unknown type
    [{"type": "point", "point": [1, 2, 3]}],                       # no fg
    [{"type": "point", "point": [1, 2], "fg": True}],              # not three numbers
    [{"type": "point", "point": [1, 2, 3], "fg": True, "x": 1}],   # an unknown key
    [{"type": "scribble", "fg": True}],                            # no volume field name
    {"type": "point", "point": [1, 2, 3], "fg": True},             # not a list
])
def test_restore_state_checks_the_prompts(client, prompts):
    sid = start(client)
    assert restore(client, sid, np.zeros(DIMS[::-1]), prompts)["error"].startswith("Invalid prompts")


def test_restore_state_checks_the_form(client):
    sid = start(client)
    empty = np.zeros(DIMS[::-1])
    r = restore(client, sid, empty, [{"type": "lasso", "file": "nowhere", "fg": False}])
    assert r["error"] == "The form has no nowhere field for a lasso prompt"
    r = client.post(f"/v2/restore_state/{sid}", files={"file": ("m.gz", volume(empty))}, data={"metadata": metadata()}).json()
    assert r["error"] == "The form has no prompts field"
    r = restore(client, sid, np.zeros([4, 4, 4]), [])  # data that doesn't fit the dimensions
    assert r["error"].startswith("Could not restore the state")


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


@pytest.mark.skipif(os.environ.get("ITKSNAP_DLS_TEST_REAL") != "1", reason="needs ITKSNAP_DLS_TEST_REAL=1, a GPU and the model")
def test_restore_state_is_exact_with_the_real_model():
    import SimpleITK as sitk
    import torch
    config.global_config.mock_models = False
    config.global_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.global_config.hf_models_path = os.environ.get("ITKSNAP_DLS_MODELS_PATH")

    # Three bright balls in noise
    zz, yy, xx = np.mgrid[:48, :96, :96]
    img = np.random.default_rng(1).normal(100, 10, zz.shape).astype(np.float32)
    for c, r in [((24, 30, 30), 8), ((20, 60, 40), 6), ((28, 50, 70), 9)]:
        img[(zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r] += 120
    sitk_img = sitk.GetImageFromArray(img)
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
