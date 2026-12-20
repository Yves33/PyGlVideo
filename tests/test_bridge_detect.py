"""Tests for GLBridge._detect() plane-layout inference (no GL context needed).

Parametrized over the stable and experimental glbridge modules (bridge_mod).
"""
from unittest.mock import MagicMock

import numpy as np
import pytest


def _player(planes, w=100, h=100):
    p = MagicMock()
    p.planes = planes
    p.width = w
    p.height = h
    return p


class TestDetect:
    def test_two_planes_is_nv12(self, bridge_mod):
        planes = [np.zeros((100, 100), np.uint8), np.zeros((50, 100), np.uint8)]
        b = bridge_mod.GLBridge(_player(planes), player_texture=0)
        assert b._detect(planes) == "nv12"

    def test_three_planes_is_yuv420(self, bridge_mod):
        planes = [np.zeros((100, 100), np.uint8) for _ in range(3)]
        b = bridge_mod.GLBridge(_player(planes), player_texture=0)
        assert b._detect(planes) == "yuv420"

    def test_one_plane_rgb(self, bridge_mod):
        planes = [np.zeros((100, 100, 3), np.uint8)]
        b = bridge_mod.GLBridge(_player(planes), player_texture=0)
        assert b._detect(planes) == "rgb"

    def test_one_plane_merged_nv12(self, bridge_mod):
        # merged Y+UV plane: height = 3*h/2 -> size = 1.5 * w * h
        planes = [np.zeros((150, 100), np.uint8)]
        b = bridge_mod.GLBridge(_player(planes), player_texture=0)
        assert b._detect(planes) == "nv12"

    def test_unsupported_plane_count_raises(self, bridge_mod):
        planes = [np.zeros((10, 10), np.uint8) for _ in range(4)]
        b = bridge_mod.GLBridge(_player(planes), player_texture=0)
        with pytest.raises(ValueError):
            b._detect(planes)
