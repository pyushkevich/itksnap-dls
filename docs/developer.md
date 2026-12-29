# Developer Guide

This guide is for people who want to modify `itksnap-dls` — add a model, add an endpoint,
or debug the server. For installing and using it, see the [Quick Start](quick_start.md).
For how to submit a change, see
[CONTRIBUTING.md](https://github.com/pyushkevich/itksnap-dls/blob/main/CONTRIBUTING.md).

## What this package is

`itksnap-dls` is a REST API server that lets ITK-SNAP perform interactive, AI-assisted
segmentation. ITK-SNAP sends an image and a stream of user interactions — clicks,
scribbles, lasso polygons — over HTTP, and the server returns a binary segmentation mask
after each one. Because it is a plain HTTP service, the model can run on a GPU machine
somewhere else entirely, which is the point: ITK-SNAP itself has no deep-learning
dependencies.

| Concern            | Library                                                    |
| ------------------ | ---------------------------------------------------------- |
| Web framework      | FastAPI + Uvicorn (ASGI)                                    |
| Deep learning      | PyTorch, with nnInteractive and SAM 2 as the wrapped models |
| Model distribution | Hugging Face Hub                                            |
| Medical image I/O  | SimpleITK                                                   |
| Public tunneling   | ngrok (optional)                                            |

## Repository layout

```
itksnap-dls/
├── itksnap_dls/
│   ├── __init__.py     # re-exports the FastAPI `app`
│   ├── __main__.py     # CLI entry point: python -m itksnap_dls
│   ├── server.py       # the FastAPI app, /status and the v2 and older routes
│   ├── api_v3.py       # the v3 routes, which ITK-SNAP 4.6.2 and later use
│   ├── masks.py        # how masks travel in the v3 API (runs within a box)
│   ├── config.py       # runtime configuration and the Hugging Face download client
│   ├── segment.py      # the list of models: which wrappers, the listing, making one
│   ├── session.py      # the in-memory session registry
│   └── models/
│       ├── base.py             # ModelWrapper, and MockModelWrapper for the mock models
│       ├── nninteractive/      # nnInteractiveWrapper and its mock
│       └── sam2/               # SAM2Wrapper and its mock
├── docs/               # Sphinx sources (this guide lives here)
├── tests/
├── .github/workflows/python-publish.yml
├── pyproject.toml
└── LICENSE.txt
```

## Architecture

There are three pieces, and the separation between them is what makes adding a model easy:

**`server.py` and `api_v3.py` own HTTP.** They define routes, decode and encode payloads,
and look up sessions. It does not know how any particular model works — it only calls the
`ModelWrapper` interface.

**`models/` owns models.** Each supported model is a package with a `ModelWrapper` subclass
that adapts that model to a single common interface, and a mock stand-in. This is the
layer to extend. `segment.py` lists the models.

**`session.py` owns state.** A `SessionManager` singleton maps a session ID to the live
`ModelWrapper` instance holding that client's image and interaction state.

```
ITK-SNAP  ──HTTP──▶  server.py  ──▶  session.py  ──▶  ModelWrapper (models/)  ──▶  PyTorch
```

### `__main__.py` — entry point

Parses CLI arguments, populates the `global_config` object imported from `config.py`,
optionally opens an ngrok tunnel, prints a connection banner listing the reachable
addresses, and starts Uvicorn.

| Flag                   | Default                            | Description                                          |
| ---------------------- | ---------------------------------- | ---------------------------------------------------- |
| `--port`, `-p`         | `8911`                             | TCP port                                              |
| `--host`, `-H`         | `0.0.0.0`                          | Bind address                                          |
| `--models-path`, `-m`  | Hugging Face default               | Directory for the model cache                         |
| `--nninteractive-model` | `nnInteractive_v2.0`              | nnInteractive weights to use, e.g. `nnInteractive_v1.0` |
| `--device`             | `cuda` if available, else `cpu`    | Torch device: `cpu`, `cuda`, or `mps`                 |
| `-k`, `--insecure`     | off                                | Skip HTTPS certificate verification                   |
| `--no-network`         | off                                | Do not contact external networks to download models   |
| `-N`, `--ngrok`        | off                                | Open a public ngrok tunnel; needs `NGROK_AUTHTOKEN`   |
| `--use-colors`         | off                                | Force colored terminal output                         |
| `--setup-only`         | off                                | Download models and exit without serving              |
| `--mock-models`        | off                                | Replace models with fast CPU stand-ins for testing    |

`--setup-only` exists so that a machine can pre-fetch weights during provisioning rather
than on a user's first click.

`--mock-models` swaps each model for a stand-in with the same ID and capabilities that does
no inference: point clicks paint a small ball, scribbles are dilated, and lassos are used
as-is. This makes it possible to test the server and the ITK-SNAP client on a machine
without a GPU.

### `config.py` — configuration

**`SegmentServerConfig`** holds runtime settings — `hf_models_path`, `device`,
`n_cpu_threads`, `https_verify`, `https_enabled`, `mock_models`, `nninteractive_model`. A single module-level instance,
`global_config`, is populated by `__main__.py` at startup and used as the default argument
to every wrapper constructor.

**`config_hf_backend()`** configures the Hugging Face HTTP client, handling both the
`configure_http_backend` and `set_client_factory` APIs depending on the installed version,
and disabling certificate verification when `--insecure` was passed.

### `models/` and `segment.py` — the models

**`ModelWrapper`** (`models/base.py`) is the interface every model implements. The class attributes declare
what the model can do, and are what `/v3/models` (and `/v2/models`) report to the client:

| Attribute      | Meaning                                                            |
| -------------- | ------------------------------------------------------------------ |
| `ID`           | Identifier used in URLs and in the model listing                   |
| `DIMENSIONS`   | `2` or `3`                                                          |
| `CHANNELS`     | Supported channel counts; an empty list means any                  |
| `INTERACTIONS` | Interaction types supported, e.g. `["point", "box", "scribble", "lasso"]` |
| `SUPPORTS_RESTORE` | Whether `restore_state` is implemented (reported as `restore_state` by `/v3/models` only, since only v3 has the `restore` route) |

A model also has an **information card**, which `/v3/models` sends as `"info"` so that a
client can show the user what they are working with: `{"name": …, "version": …, "url": …,
"citation": …, "license": …}`. It comes from the class attributes `NAME` (the `ID` if not
set), `URL`, `CITATION` and `LICENSE` (of the weights), and from the class method
`version(config)`, which says which version sessions will use (for nnInteractive, the
weights: `v2.0`). What is not known is left out, so clients must treat every field, and
`"info"` itself, as optional. `/v2/models` does not have it.

The instance methods form the segmentation lifecycle:

| Method                                              | Purpose                                      |
| --------------------------------------------------- | -------------------------------------------- |
| `set_image(sitk_image)`                             | Load the image and prepare inference state   |
| `add_point_interaction(index_itk, include_interaction)` | Apply a click                             |
| `add_scribble_interaction(mask, include_interaction)` | Apply a scribble, given as a `BoxMask`      |
| `add_lasso_interaction(mask, include_interaction)`    | Apply a lasso, given as a `BoxMask`         |
| `reset_interactions()`                              | Clear prompts, keep the loaded image         |
| `restore_state(mask_arr, prompts)`                  | Put the session back to an earlier state of the current object (see below) |
| `get_result()`                                      | Return the current mask as a SimpleITK image |

`include_interaction` distinguishes a positive prompt (include this region) from a negative
one (exclude it). The `add_*_interaction` methods return the bounding box of the region that
changed (numpy order, `[start, end)` for each axis), or `None`.

Scribbles and lassos come as a **`BoxMask`** (`masks.py`): the voxels of the mask's bounding
box (`box`), where the box is in the image (`index`, `bounds`), and the shape of the image,
all in numpy order. A scribble is tiny next to the image, so nothing the size of the image
is made for it: `nnInteractiveWrapper` hands the box to nnInteractive with
`interaction_bbox`. A model that needs the whole mask calls `to_array()`.

The server keeps the image it gave to `set_image()` in the wrapper's `image` attribute, so
that the masks a v3 client sends can be checked against the image's size.

**nnInteractive weights.** `nnInteractiveWrapper` downloads one model folder of
`MIC-DKFZ/nnInteractive` from Hugging Face: `HF_MODEL_NAME` (`nnInteractive_v2.0`), or the
one named with `--nninteractive-model`. The model ID that clients see is `nnInteractive`
either way.

**`restore_state`** lets a client undo and redo on the server. The client keeps the history
of the object it is working on (the mask after each interaction, and the prompts) and, when
the user undoes or redoes, sends the mask after interaction *k* with the prompts of
interactions 1 to *k*. The wrapper makes the mask the previous segmentation and adds the
prompts again, in order, without running the model. nnInteractive then predicts exactly
what it would have at that point; replaying the prompts matters, since the mask alone gives
slightly different predictions. With no prompts, `restore_state` starts an object from an
existing mask.

Two wrappers ship today, each in its own package: **`nnInteractiveWrapper`**
(`models/nninteractive/`; 3D, single-channel, all four interaction types) and
**`SAM2Wrapper`** (`models/sam2/`; point interactions). Each package also has the model's
mock stand-in, a subclass of `MockModelWrapper` with the same ID and capabilities.

In `segment.py`, **`get_model_classes()`** returns the wrappers, or their mocks with
`--mock-models`. **`get_model_listing()`** builds the `/v3/models` and `/v2/models` response by reading the class attributes
of each registered wrapper. **`instantiate_model_wrapper(repo_id, config)`** maps an `ID`
back to a constructed wrapper.

### `session.py` — session state

`SessionManager` maps session IDs to sessions — `create_session`, `get_session`,
`delete_session`, `make_room` — with a module-level singleton, `session_manager`. A
session's value is the live `ModelWrapper`, which is holding the model and the image on the
GPU.

Two consequences worth knowing:

- **Sessions are in-memory and per-process.** Restarting the server drops every session,
  and the server cannot be scaled across multiple worker processes without a shared store.
- **There are at most a few sessions.** Clients don't always end their sessions (a crash,
  a closed laptop), and each one holds a model on the GPU. So before a session is started,
  `make_room` ends the least recently used ones, keeping at most 3
  (`ITKSNAP_DLS_MAX_SESSIONS`). A client whose session was ended gets a 404 with
  `{"detail": "Invalid session"}` (v3) or `{"error": "Invalid session"}` (v2), and should
  start a new one.

### `server.py` and `api_v3.py` — HTTP layer

`server.py` defines `app`, the FastAPI instance re-exported from `__init__.py`, with
`/status` and the v2 and older routes. The v3 routes are an `APIRouter` in `api_v3.py`,
which `server.py` includes.

Every v3 interaction handler follows the same shape, which is worth recognizing before you
add one:

1. Look up the session with `get_session()`, which raises a 404 if it is unknown.
2. Check that the model supports the interaction, and read any mask as a `BoxMask`
   inside the session's image (`read_mask()`). Problems are a 400.
3. Call the corresponding `ModelWrapper` method (`run_model()`, which reports a
   `ValueError` from the model as a 400).
4. Return the session's mask with `result()`: `{"mask": <base64>, "t_model": …,
   "changed_box": {"index": …, "size": …}}`, the box being in ITK order and only there if
   the model reports it.
5. Log timings for the inference and encoding steps.

Errors in v3 are HTTP status codes with FastAPI's `{"detail": …}` body: 404 for an unknown
session, 400 for a request that can't be carried out, 422 for a malformed one. Successful
requests return 200. The v2 routes report errors as `{"error": …}` with a 200, as released
ITK-SNAP versions expect.

**Image transfer format.** Images move as gzip-compressed raw buffers plus a JSON
`metadata` form field with `dimensions`, `components_per_pixel` and (in v3)
`component_type`, a numpy type name such as `"float32"` (v2 always reads `float32`). The
buffer is reshaped using `metadata["dimensions"]` **reversed** — SimpleITK arrays are
indexed as `(z, y, x)` while the metadata lists dimensions in `(x, y, z)` order — and
becomes a vector image when `components_per_pixel` is greater than one. Getting this
ordering wrong produces a transposed image rather than an error, so it is worth being
careful here.

**Mask transfer format (v3).** Masks, in both directions, are the runs of their voxels
within their bounding box, rather than whole volumes (`masks.py`). The data is a gzipped
array of little-endian `uint32`: the box (`x0, y0, z0, sx, sy, sz`, ITK order, in voxels of
the image), then, for each row of the box (x fastest, then y, then z), the run lengths
along the row, alternating off and on, starting with an off run that may be 0. The runs of
a row add up to `sx`. An empty mask is a box of size 0 with no runs, and a 2D mask is a box
one voxel deep. Masks carry no metadata of their own: the server puts them on the grid of
the session's image. For a large result (7.5 million voxels in a 512 × 512 × 300 image)
this is 18 KB, made in 43 ms, where the v2 encoding (base64 of gzipped `int8`, one per
voxel) is 238 KB and takes 1.4 s.

In v2, masks are sent like images (`float32`, with `metadata`), and results come back as
base64 of gzipped `int8`, one per voxel.

## REST API

The v3 API, which ITK-SNAP 4.6.2 and later use:

| Method | Route                                  | Purpose                                          |
| ------ | -------------------------------------- | ------------------------------------------------ |
| GET    | `/status`                              | Health check; returns the package version and `api_versions` |
| GET    | `/v3/models`                           | List available models and their capabilities     |
| POST   | `/v3/sessions`                         | Start a session: JSON `{"model": <id>}`, returns `{"session_id": …}` |
| DELETE | `/v3/sessions/{session_id}`            | End the session and free its memory              |
| POST   | `/v3/sessions/{session_id}/image`      | Upload the image to segment: multipart `file` + `metadata` |
| POST   | `/v3/sessions/{session_id}/point`      | A click: JSON `{"point": [x, y, z], "foreground": bool}` (`[x, y]` for a 2D model) |
| POST   | `/v3/sessions/{session_id}/scribble`   | A scribble: multipart `mask` + `foreground`      |
| POST   | `/v3/sessions/{session_id}/lasso`      | A lasso: multipart `mask` + `foreground`         |
| POST   | `/v3/sessions/{session_id}/reset`      | Clear prompts, keep the image                    |
| POST   | `/v3/sessions/{session_id}/restore`    | Put the session back to an earlier state: multipart `mask` and `prompts` (JSON list of `{"type": "point", "point": [x, y, z], "foreground": …}` or `{"type": "scribble" \| "lasso", "mask": <form field>, "foreground": …}`) |

The v2 and older routes, which released versions of ITK-SNAP use:

| Method | Route                                         | Purpose                                          |
| ------ | --------------------------------------------- | ------------------------------------------------ |
| GET    | `/v2/models`                                  | List available models and their capabilities     |
| GET    | `/v2/start_session/{model_id}`                | Start a session with a named model               |
| GET    | `/start_session`                              | Legacy: start a session with nnInteractive       |
| POST   | `/v2/upload_raw/{session_id}`                 | Upload the image to segment                      |
| GET    | `/v2/process_point_interaction/{session_id}`  | Apply a click (`point=`, repeated; `foreground=`) |
| GET    | `/process_point_interaction/{session_id}`     | Legacy: same, with separate `x=`, `y=`, `z=`     |
| POST   | `/process_scribble_interaction/{session_id}`  | Apply a scribble mask                            |
| POST   | `/process_lasso_interaction/{session_id}`     | Apply a lasso mask                               |
| GET    | `/v2/reset_interactions/{session_id}`         | Clear prompts, keep the image                    |
| GET    | `/v2/end_session/{session_id}`                | End the session and free its memory              |

FastAPI serves interactive documentation for all of this at `http://<host>:<port>/docs` —
the fastest way to try a route by hand.

**The v2 and unprefixed routes are a compatibility surface, not duplicates to clean up.**
Released versions of ITK-SNAP call them. Several are registered by stacking two decorators
on one handler, so the `/v2` and legacy paths stay in step automatically. Removing them
breaks installed clients.

## Development setup

```bash
git clone https://github.com/pyushkevich/itksnap-dls.git
cd itksnap-dls
python -m venv .venv && source .venv/bin/activate    # Python 3.10 or newer
pip install -e ".[test]"

python -m itksnap_dls --port 8911                    # run the server
python -m itksnap_dls --setup-only                   # just download models
python -m itksnap_dls --mock-models                  # run without GPU/models
pytest                                               # fast tests
```

Building these docs:

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

## Adding a model

The model layer is designed so that this touches one new package plus one line elsewhere.

**1. Write the wrapper** in a new package, `models/mymodel/` (with `wrapper.py`, and an
`__init__.py` that imports the wrapper and its mock), declaring its capabilities and
implementing the lifecycle methods:

```python
class MyModelWrapper(ModelWrapper):
    HF_REPO_ID = "my-org/my-model"

    ID = "MyModel"
    DIMENSIONS = 3
    CHANNELS = [1]
    INTERACTIONS = ["point", "scribble"]

    def __init__(self, config: SegmentServerConfig = global_config):
        config_hf_backend()
        # download weights via huggingface_hub, honoring config.hf_models_path,
        # and move the model to config.device
        ...

    def set_image(self, sitk_image):
        ...

    def add_point_interaction(self, index_itk, include_interaction):
        ...

    def get_result(self) -> sitk.Image:
        ...
```

Only implement the interaction methods you list in `INTERACTIONS`. Add a mock next to it
(`class MyModelMockWrapper(MockModelWrapper)` copying the class attributes), so the server
and ITK-SNAP can be tested with the model on a machine without a GPU.

**2. Register it** in `get_model_classes()` in `segment.py`, in both lists (the wrappers,
and the mocks).

**3. Declare heavy dependencies as an optional extra** in `pyproject.toml`, following the
`totalseg` extra, rather than adding them to the base dependencies. The base install
already pulls in PyTorch and is large.

**4. Add a test**, with an `integration_<model>` marker registered in `pyproject.toml` if
it needs real weights.

No change to `server.py` or `api_v3.py` is required: routes dispatch through
`ModelWrapper`, and `/v3/models` picks up the new entry from the class attributes.

## Adding an endpoint

Add the handler to `api_v3.py`, following the shape described above. For a new interaction
type, also add the corresponding method to `ModelWrapper` and to every wrapper that
declares support for it, and list the type in that wrapper's `INTERACTIONS`.

New routes go in the v3 router. Do not change the meaning of an existing route — add a new
one and let old clients keep using the old path. A change to the format of existing routes
is a new API version, with its own prefix, listed in `/status`'s `api_versions`.

## Conventions

- **The wrapper interface is the extension point.** Model-specific behavior belongs in
  the model's package under `models/`; if you find yourself adding an `if model_id == ...` branch to `server.py`,
  the capability probably belongs on `ModelWrapper` instead.
- **Configuration flows through `global_config`,** populated once at startup. Wrappers take
  it as a defaulted constructor argument, which keeps them testable with a custom config.
- **Report errors with HTTP status codes** in v3, by raising `HTTPException` with a
  message in `detail`, which the ITK-SNAP client shows. The v2 routes keep their
  `{"error": ...}` replies.
- **Log timings** around inference and encoding. The existing handlers do this, and it is
  what makes remote performance problems diagnosable.

## Releasing

Version is set in `pyproject.toml`. Publication to PyPI is automated by
`.github/workflows/python-publish.yml`. Because ITK-SNAP clients in the field talk to
whatever server version a user installed, bump the version on any API-visible change and
note it in the release.
