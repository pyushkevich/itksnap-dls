# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

`itksnap-dls` is a FastAPI-based HTTP server that bridges [ITK-SNAP](https://itksnap.org) (a medical image segmentation GUI) to GPU-accelerated deep learning models. ITK-SNAP connects over HTTP to this server, uploads image slabs, sends user interactions (point clicks, scribbles, lasso polygons), and receives back binary segmentation masks.

The two supported models are:
- **nnInteractive** (`MIC-DKFZ/nnInteractive` on HuggingFace) — 3D volumetric segmentation; primary model
- **SAM2** (`facebook/sam2.1-hiera-large`) — 2D slice-based segmentation

## Running the server

```bash
# Standard run (auto-detects GPU)
python -m itksnap_dls

# Typical dev invocation (matches VSCode launch config)
python -m itksnap_dls -k --no-network

# Key CLI flags
python -m itksnap_dls --port 8911 --device cuda --models-path /path/to/models
python -m itksnap_dls -k          # skip HTTPS cert verification (needed on many systems)
python -m itksnap_dls --no-network  # don't attempt to download models from HuggingFace
python -m itksnap_dls --setup-only  # download models then exit (no server)
python -m itksnap_dls --mock-models  # fast CPU stand-ins instead of real models (for testing)
python -m itksnap_dls --nninteractive-model nnInteractive_v1.0  # earlier nnInteractive weights (default: nnInteractive_v2.0)
python -m itksnap_dls -N           # expose via ngrok (requires NGROK_AUTHTOKEN env var)
```

Default port is **8911**. The server prints all accessible URLs at startup.

## Installing for development

```bash
pip install -e .
```

## Building for PyPI

```bash
python -m build
```

Publishing to PyPI is automated by `.github/workflows/python-publish.yml`, which runs when a GitHub release is published and can also be started manually (`gh workflow run python-publish.yml`). Bump `version` in `pyproject.toml` first: PyPI rejects re-uploads of an existing version, so a second run for the same version fails at the publish step.

## Tests

```bash
pip install -e ".[test]" && pytest
```

`tests/test_server.py` drives the app with the mock models, and `tests/test_masks.py` checks the v3 mask encoding. Two checks with the real nnInteractive model run only with `ITKSNAP_DLS_TEST_REAL=1`: that `restore_state` is exact, and that scribbles and lassos sent as boxes give what whole masks give (they download the model and are slow without a GPU; `ITKSNAP_DLS_MODELS_PATH` points at downloaded models, `ITKSNAP_DLS_TEST_MODEL` picks the weights, e.g. `nnInteractive_v1.0`).

## Sessions

Each session holds a model on the GPU, so `SessionManager` keeps at most 3 (`ITKSNAP_DLS_MAX_SESSIONS`): `start_session` first ends the least recently used ones. Clients whose session was ended get a 404 with `{"detail": "Invalid session"}` (v3), or `{"error": "Invalid session"}` (v2).

## Code architecture

All server code lives in `itksnap_dls/`:

| File | Role |
|------|------|
| `__main__.py` | CLI entry point; argument parsing, GPU detection, ngrok setup, uvicorn launch |
| `server.py` | FastAPI app; `/status` and the v2 and older endpoints, which released ITK-SNAP versions use |
| `api_v3.py` | The v3 endpoints (`/v3/...`), which ITK-SNAP 4.6.2 and later use |
| `masks.py` | `encode_mask()` and `decode_mask()`: masks as runs within their bounding box (v3); `BoxMask`, a mask kept as the voxels of its box, which is how scribbles and lassos reach the models |
| `config.py` | `SegmentServerConfig` (`global_config`) and `config_hf_backend()` |
| `segment.py` | The list of models: `get_model_classes()` (real or mock), `get_model_listing()`, `instantiate_model_wrapper()` |
| `models/base.py` | `ModelWrapper`, the interface every model implements, and `MockModelWrapper` |
| `models/nninteractive/` | `nnInteractiveWrapper` and `nnInteractiveMockWrapper` |
| `models/sam2/` | `SAM2Wrapper` and `SAM2MockWrapper` |
| `session.py` | In-memory `SessionManager` keyed by UUID string |

**Request flow (v3):**
1. `POST /v3/sessions` with `{"model": "nnInteractive"}` → server instantiates the model, returns `session_id`
2. `POST /v3/sessions/{session_id}/image` with a gzip-compressed array + JSON metadata → server decodes it to a SimpleITK image, calls `seg.set_image()` and keeps the image in `seg.image`
   (the nnInteractive weights are `nnInteractive_v2.0`, or what `--nninteractive-model` names; the model ID is `nnInteractive` either way)
3. `POST /v3/sessions/{session_id}/point` with `{"point": [x, y, z], "foreground": true}` (or `scribble`/`lasso` with a `mask`) → server runs inference, returns the mask as runs (base64 in `"mask"`)
4. `DELETE /v3/sessions/{session_id}` when done

v3 errors are HTTP status codes with `{"detail": ...}`: 404 unknown session, 400 a request that can't be carried out, 422 malformed. The **v2 and legacy endpoints** (`/v2/...` and unprefixed) stay exactly as released ITK-SNAP versions expect: errors as `{"error": ...}` with a 200, masks as whole volumes. Don't change them.

**Mask encoding (v3):** a gzipped array of little-endian uint32: the bounding box (x0, y0, z0, sx, sy, sz, ITK order, image voxels), then for each row of the box (x fastest) the run lengths, alternating off/on and starting with off (may be 0), summing to sx. Empty mask: box of size 0, no runs. 2D masks are a box one voxel deep. The ITK-SNAP side is in `DeepLearningSegmentationModel.cxx` (`EncodeMaskRuns`, `DecodeMaskRuns`).

**Image encoding convention:** Images are transmitted as raw bytes, gzip-compressed, with a separate JSON `metadata` field containing `dimensions` (list, x-y-z order), `components_per_pixel` and, in v3, `component_type` (a numpy type name; v2 always reads float32). ITK index ordering is reversed relative to numpy array ordering — `nnInteractiveWrapper.add_point_interaction` handles this with `index_itk[::-1]`.

**`SegmentServerConfig`** is a global singleton (`global_config` in `config.py`) mutated by `__main__.py` before models are loaded. It controls device, models cache path, HTTPS behavior, and `mock_models`.

**Mock models:** with `--mock-models`, `get_model_classes()` returns `nnInteractiveMockWrapper` and `SAM2MockWrapper` instead of the real wrappers. They advertise the same IDs and capabilities but perform no inference (points paint a ball, scribbles are dilated, lassos are used as-is), so the server and ITK-SNAP client can be tested on CPU without downloading models. The model listings and starting a session go through `get_model_classes()`.

## API reference

See `docs/developer.md` ("REST API") for the full tables. v3:

`GET /status` — health check, returns version and `api_versions` (`[2, 3]`)  
`GET /v3/models` — list models with their capabilities (dimensions, channels, interaction types, `restore_state`) and their information card (`"info"`: `name`, `version`, `url`, `citation`, `license`, each only if known; from `ModelWrapper.info()`). Note: nnInteractive advertises `"box"`, but there is no box interaction endpoint yet  
`POST /v3/sessions` — JSON `{"model": "nnInteractive" | "SAM2"}`  
`DELETE /v3/sessions/{session_id}` — frees the session  
`POST /v3/sessions/{session_id}/image` — multipart: `file` (gzipped raw voxels) + `metadata` (JSON string)  
`POST /v3/sessions/{session_id}/point` — JSON `{"point": [x, y, z], "foreground": bool}`, `[x, y]` for a 2D model  
`POST /v3/sessions/{session_id}/scribble`, `/lasso` — multipart: `mask` (runs) + `foreground`  
`POST /v3/sessions/{session_id}/reset` — clears all interactions for a session  
`POST /v3/sessions/{session_id}/restore` — puts the session back to an earlier state of the current object: multipart `mask` (the mask after interaction k) and `prompts` (JSON list of the prompts of interactions 1..k: `{"type": "point", "point": [...], "foreground": ...}` or `{"type": "scribble" | "lasso", "mask": <form field>, "foreground": ...}`). The prompts are added again without running the model, so the next prediction is exactly what it would have been. Models advertise it with `"restore_state": true`  

Interactions return `{"mask": <base64 runs>, "t_model": ..., "changed_box": {"index": [...], "size": [...]}}` (`changed_box` only if the model reports it).
