"""
How masks travel between ITK-SNAP and the server in the v3 API.

A mask is sent as the runs of its voxels within its bounding box, rather than
as a whole volume. Lesions and strokes are small compared to the image, so this
is much less data, and it is much faster to make on both sides.

The encoded mask is a gzipped array of little-endian uint32 numbers:

- the box: x0, y0, z0 (the index of its first voxel) and sx, sy, sz (its size),
  in ITK order (x fastest), in voxels of the image;
- then, for each row of the box (x fastest, then y, then z), the lengths of the
  runs along the row, alternating off and on, starting with an off run (which
  may be 0). The runs of a row add up to sx.

An empty mask is a box of size 0, 0, 0 with no runs. A 2D mask is a box with
z0 = 0 and sz = 1.
"""
import gzip

import numpy as np

HEADER = 6


def encode_mask(arr) -> bytes:
    """Encode a mask, given as a numpy array in numpy order (z, y, x) or (y, x)"""
    a = np.asarray(arr) != 0
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3:
        raise ValueError(f"A mask must be 2D or 3D, not {a.ndim}D")

    # The bounding box, in numpy order
    zs = np.flatnonzero(a.any(axis=(1, 2)))
    if len(zs) == 0:
        return gzip.compress(np.zeros(HEADER, "<u4").tobytes())
    ys = np.flatnonzero(a.any(axis=(0, 2)))
    xs = np.flatnonzero(a.any(axis=(0, 1)))
    box = a[zs[0]:zs[-1] + 1, ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    sz, sy, sx = box.shape
    rows = box.reshape(-1, sx)

    # A run ends wherever the value changes along a row, and at the end of the
    # row. A row that starts on gets an empty off run first, which is why the
    # first column counts as a change when it is on
    ends = np.empty((rows.shape[0], sx + 1), bool)
    ends[:, 0] = rows[:, 0]
    ends[:, 1:sx] = rows[:, 1:] != rows[:, :-1]
    ends[:, sx] = True
    flat = np.flatnonzero(ends)
    row, x = flat // (sx + 1), flat % (sx + 1)

    # Each run goes from the end of the run before it, or from the start of
    # its row
    start = np.empty_like(x)
    start[0] = 0
    start[1:] = x[:-1]
    start[np.r_[True, row[1:] != row[:-1]]] = 0
    runs = x - start

    header = [xs[0], ys[0], zs[0], sx, sy, sz]
    return gzip.compress(np.concatenate([header, runs]).astype("<u4").tobytes(), compresslevel=6)


def decode_mask(data: bytes, shape) -> np.ndarray:
    """
    Decode a mask onto an image of a given shape, in numpy order (z, y, x) or
    (y, x). Returns a boolean array of that shape. Raises ValueError if the data
    is not a valid mask for the image
    """
    try:
        v = np.frombuffer(gzip.decompress(data), "<u4").astype(np.int64)
    except (OSError, EOFError, ValueError) as e:
        raise ValueError(f"The mask could not be read: {e}")
    if len(v) < HEADER:
        raise ValueError("The mask is too short to have a box")

    shape = tuple(shape)
    shape3 = (1,) + shape if len(shape) == 2 else shape
    out = np.zeros(shape3, bool)
    x0, y0, z0, sx, sy, sz = v[:HEADER]
    runs = v[HEADER:]

    # An empty mask
    if sx == 0 or sy == 0 or sz == 0:
        if sx or sy or sz or len(runs):
            raise ValueError("An empty mask must have a box of size 0, 0, 0 and no runs")
        return out.reshape(shape)

    if z0 + sz > shape3[0] or y0 + sy > shape3[1] or x0 + sx > shape3[2]:
        raise ValueError(f"The mask's box (index {[x0, y0, z0]}, size {[sx, sy, sz]}) "
                         f"is not inside the image (size {list(shape3[::-1])})")
    if runs.sum() != sx * sy * sz:
        raise ValueError("The runs of the mask don't cover its box")

    # The row of each run. A run may not cross the end of its row, and only the
    # first run of a row may be empty (an empty run anywhere else would be read
    # as the first run of the next row)
    start = np.cumsum(runs) - runs
    row = start // sx
    first = np.r_[True, row[1:] != row[:-1]]
    if np.any((start + runs - 1) // sx > row) or np.any((runs == 0) & ~first):
        raise ValueError("The runs of the mask don't follow its rows")

    # Runs alternate off and on within each row
    first_index = np.maximum.accumulate(np.where(first, np.arange(len(runs)), 0))
    on = (np.arange(len(runs)) - first_index) % 2 == 1
    box = np.repeat(on, runs).reshape(sz, sy, sx)
    out[z0:z0 + sz, y0:y0 + sy, x0:x0 + sx] = box
    return out.reshape(shape)
