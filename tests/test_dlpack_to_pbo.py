"""dlpack_to_pbo padded-row repack: single-call upload with correct bytes.

The padded source -> tight destination path used to loop over every row and
call glBufferSubData per row (thousands of GL round-trips per frame); it now
repacks into a staging buffer with one vectorized copy and uploads in a single
call. These tests verify byte-for-byte equivalence and the call count without
needing a GL context (glBufferSubData is faked).
"""
import ctypes

import numpy as np
import pytest

from pyglvideo import _glcommon


class _FakeGL:
    def __init__(self):
        self.calls = []

    def subdata(self, target, offset, size, data):
        self.calls.append((offset, size, ctypes.string_at(data, size)))


def _fake(monkeypatch):
    fake = _FakeGL()
    monkeypatch.setattr(_glcommon, "glBufferSubData", fake.subdata)
    return fake


def _padded_rgb(width=8, height=4, pad=8, value=(200, 30, 30)):
    base = np.tile(np.array([[value]], np.uint8), (height, width + pad, 1))
    return base[:, :width, :]


def test_padded_rows_single_call_tight_bytes(monkeypatch):
    fake = _fake(monkeypatch)
    arr = _padded_rgb()
    info = _glcommon.__gl_unpack__(arr)
    tight = np.ascontiguousarray(arr)
    assert info.stride > tight.shape[1] * 3
    _glcommon.dlpack_to_pbo(info, pbo=1, offset=0, dst_stride=tight.shape[1] * 3)
    assert len(fake.calls) == 1
    offset, size, data = fake.calls[0]
    assert size == tight.nbytes
    assert np.frombuffer(data, np.uint8).reshape(tight.shape).tolist() == tight.tolist()


def test_padded_rows_unaligned_width_and_offset(monkeypatch):
    fake = _fake(monkeypatch)
    width, height, pad = 13, 5, 3
    base = np.random.default_rng(0).integers(0, 256, (height, width + pad, 3), np.uint8)
    arr = base[:, :width, :]
    info = _glcommon.__gl_unpack__(arr)
    tight = np.ascontiguousarray(arr)
    offset = 17
    _glcommon.dlpack_to_pbo(info, pbo=1, offset=offset, dst_stride=tight.shape[1] * 3)
    assert len(fake.calls) == 1
    off, size, data = fake.calls[0]
    assert (off, size) == (offset, tight.nbytes)
    assert np.frombuffer(data, np.uint8).reshape(tight.shape).tolist() == tight.tolist()


def test_equal_stride_bulk_path_unchanged(monkeypatch):
    fake = _fake(monkeypatch)
    arr = np.tile(np.array([[7, 9, 11]], np.uint8), (4, 8, 1))
    info = _glcommon.__gl_unpack__(arr)
    _glcommon.dlpack_to_pbo(info, pbo=1, offset=0)
    assert len(fake.calls) == 1
    off, size, data = fake.calls[0]
    assert (off, size) == (0, arr.nbytes)
    assert np.frombuffer(data, np.uint8).reshape(arr.shape).tolist() == arr.tolist()


def test_wider_dst_stride_zeros_padding(monkeypatch):
    fake = _fake(monkeypatch)
    arr = np.arange(4 * 6, dtype=np.uint8).reshape(4, 6)
    info = _glcommon.__gl_unpack__(arr)
    _glcommon.dlpack_to_pbo(info, pbo=1, offset=0, dst_stride=10)
    assert len(fake.calls) == 1
    off, size, data = fake.calls[0]
    assert size == 40
    buf = np.frombuffer(data, np.uint8).reshape(4, 10)
    assert buf[:, :6].tolist() == arr.tolist()
    assert (buf[:, 6:] == 0).all()
