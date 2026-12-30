"""CPU-path tests for __gl_unpack__ (no GL context needed).

Parametrized over the stable and experimental glbridge modules (bridge_mod).
"""
import numpy as np


class TestGlUnpackCPU:
    def test_rgb_3d(self, bridge_mod):
        arr = np.zeros((100, 200, 3), np.uint8)
        info = bridge_mod.__gl_unpack__(arr)
        assert info.height == 100
        assert info.width == 200
        assert info.components == 3
        assert info.device_type == 1          # CPU
        assert info.size_in_bytes == 100 * 200 * 3

    def test_gray_2d(self, bridge_mod):
        arr = np.zeros((100, 200), np.uint8)
        info = bridge_mod.__gl_unpack__(arr)
        assert info.components == 1
        assert info.size_in_bytes == 100 * 200

    def test_strided_rows(self, bridge_mod):
        """Padded rows: stride > width must be preserved, not collapsed."""
        base = np.zeros(100 * 256, np.uint8)
        arr = np.lib.stride_tricks.as_strided(
            base, shape=(100, 200), strides=(256, 1))
        info = bridge_mod.__gl_unpack__(arr)
        assert info.stride == 256
        assert info.width == 200
        assert info.size_in_bytes == 256 * 100

    def test_typestr_uint8(self, bridge_mod):
        arr = np.zeros((10, 10), np.uint8)
        info = bridge_mod.__gl_unpack__(arr)
        assert info.typestr == "|u1"
