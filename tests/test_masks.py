"""Tests of the run encoding of masks in the v3 API (masks.py)"""
import gzip

import numpy as np
import pytest

from itksnap_dls.masks import BoxMask, decode_mask, decode_mask_box, encode_mask


def words(data):
    return np.frombuffer(gzip.decompress(data), "<u4").tolist()


def encode_words(w):
    return gzip.compress(np.asarray(w, "<u4").tobytes())


def test_a_small_mask_is_its_box_and_runs():
    m = np.zeros((4, 5, 6), bool)  # z, y, x
    m[1, 2, 1:3] = True
    m[1, 3, 3] = True
    m[2, 2, 2:4] = True
    # Box at x 1, y 2, z 1, of size 3 x 2 x 2; each row starts with an off run
    assert words(encode_mask(m)) == [1, 2, 1, 3, 2, 2,
                                     0, 2, 1,     # z 1, y 2: on on off
                                     2, 1,        # z 1, y 3: off off on
                                     1, 2,        # z 2, y 2: off on on
                                     3]           # z 2, y 3: all off


def test_an_empty_mask_has_an_empty_box():
    assert words(encode_mask(np.zeros((3, 4, 5)))) == [0, 0, 0, 0, 0, 0]
    assert not decode_mask(encode_mask(np.zeros((3, 4, 5))), (3, 4, 5)).any()


@pytest.mark.parametrize("seed", range(20))
def test_random_masks_come_back_the_same(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(rng.integers(1, 12, 3))
    m = rng.random(shape) < rng.choice([0.02, 0.3, 0.9])
    assert (decode_mask(encode_mask(m), shape) == m).all()


def test_full_and_single_voxel_masks_come_back_the_same():
    for m in (np.ones((3, 4, 5), bool), np.pad(np.ones((1, 1, 1), bool), 2)):
        assert (decode_mask(encode_mask(m), m.shape) == m).all()


def test_a_decoded_box_is_only_as_big_as_the_mask():
    m = np.zeros((40, 50, 60), bool)  # z, y, x
    m[7, 10:13, 20:25] = True
    m[7, 11, 22] = False
    b = decode_mask_box(encode_mask(m), m.shape)
    assert b.box.shape == (1, 3, 5) and b.index == (7, 10, 20) and b.shape == m.shape
    assert b.bounds == [[7, 8], [10, 13], [20, 25]]
    assert not b.empty and (b.to_array() == m).all()


@pytest.mark.parametrize("seed", range(10))
def test_boxes_from_arrays_and_from_encoded_masks_agree(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(rng.integers(1, 12, int(rng.choice([2, 3]))))
    m = rng.random(shape) < rng.choice([0.02, 0.3])
    a, b = BoxMask.from_array(m.astype(np.float32)), decode_mask_box(encode_mask(m), shape)
    assert a.index == b.index and a.box.shape == b.box.shape and (a.box == b.box).all()
    assert (a.to_array() == m).all()


def test_an_empty_box_has_no_voxels():
    for b in (BoxMask.from_array(np.zeros((3, 4, 5))), decode_mask_box(encode_mask(np.zeros((3, 4, 5))), (3, 4, 5))):
        assert b.empty and b.box.shape == (0, 0, 0) and not b.to_array().any()


def test_2d_masks_have_a_box_one_voxel_deep():
    m = np.zeros((6, 7), bool)  # y, x
    m[2:4, 3] = True
    w = words(encode_mask(m))
    assert w[:6] == [3, 2, 0, 1, 2, 1]
    back = decode_mask(encode_mask(m), m.shape)
    assert back.shape == m.shape and (back == m).all()


@pytest.mark.parametrize("w, message", [
    ([1, 2, 3], "too short"),
    ([0, 0, 0, 0, 0, 0, 5], "empty mask"),
    ([3, 0, 0, 4, 1, 1, 0, 4], "not inside the image"),       # x 3..6 in an image 5 wide
    ([0, 0, 0, 2, 2, 1, 0, 1], "don't cover its box"),
    ([0, 0, 0, 2, 2, 1, 1, 3], "don't follow its rows"),      # a run across two rows
    ([0, 0, 0, 2, 2, 1, 0, 1, 0, 1, 2], "don't follow its rows"),  # an empty run inside a row
])
def test_bad_masks_are_errors(w, message):
    with pytest.raises(ValueError, match=message):
        decode_mask(encode_words(w), (2, 3, 5))


def test_data_that_is_not_gzipped_is_an_error():
    with pytest.raises(ValueError, match="could not be read"):
        decode_mask(b"not a mask", (2, 3, 5))
