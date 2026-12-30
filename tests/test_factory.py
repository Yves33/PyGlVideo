"""Tests for the FrameGrabber / FrameRecorder factory dispatch."""
from unittest.mock import MagicMock, patch

import pytest

import pyglvideo


class TestFrameGrabberDispatch:
    def test_av_backend(self):
        with patch.object(pyglvideo, "AV_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameGrabberAV") as mock_cls:
            mock_cls.return_value = MagicMock()
            result = pyglvideo.FrameGrabber(backend="av", hwaccel="cuda")
            mock_cls.assert_called_once_with(hwaccel="cuda")
            assert result is mock_cls.return_value

    def test_av_kwargs_filtered(self):
        """Only whitelisted kwargs are forwarded to the backend constructor."""
        with patch.object(pyglvideo, "AV_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameGrabberAV") as mock_cls:
            mock_cls.return_value = MagicMock()
            pyglvideo.FrameGrabber(backend="av", hwaccel="cuda",
                                  bogus=123, tgt_format="rgb24")
            _, kwargs = mock_cls.call_args
            assert kwargs == {"hwaccel": "cuda", "tgt_format": "rgb24"}

    def test_vali_uses_vali_flag_not_pil(self):
        """Regression: backend='vali' must check VALI_AVAILABLE, not PIL_AVAILABLE."""
        with patch.object(pyglvideo, "VALI_AVAILABLE", True), \
             patch.object(pyglvideo, "PIL_AVAILABLE", False), \
             patch.object(pyglvideo, "FrameGrabberVALI", create=True) as mock_cls:
            mock_cls.return_value = MagicMock()
            result = pyglvideo.FrameGrabber(backend="vali", is_hw_owned=True)
            assert result is not None
            mock_cls.assert_called_once_with(is_hw_owned=True)

    def test_vali_unavailable_raises(self):
        with patch.object(pyglvideo, "VALI_AVAILABLE", False):
            with pytest.raises(ValueError, match="not available"):
                pyglvideo.FrameGrabber(backend="vali")

    def test_auto_backend_resolves(self):
        """backend='auto' (default) picks the first available backend, never None."""
        with patch.object(pyglvideo, "VALI_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameGrabberVALI", create=True) as mock_vali, \
             patch.object(pyglvideo, "FrameGrabberAV", create=True) as mock_av:
            mock_vali.return_value = MagicMock()
            mock_av.return_value = MagicMock()
            pyglvideo.FrameGrabber()
            mock_vali.assert_called_once_with()
            mock_av.assert_not_called()
        with patch.object(pyglvideo, "VALI_AVAILABLE", False), \
             patch.object(pyglvideo, "AV_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameGrabberAV", create=True) as mock_av:
            mock_av.return_value = MagicMock()
            pyglvideo.FrameGrabber()
            mock_av.assert_called_once_with()

    def test_pil_backend(self):
        with patch.object(pyglvideo, "PIL_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameGrabberPIL", create=True) as mock_cls:
            mock_cls.return_value = MagicMock()
            result = pyglvideo.FrameGrabber(backend="pil", fps=30)
            mock_cls.assert_called_once_with(fps=30)
            assert result is mock_cls.return_value

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="not available"):
            pyglvideo.FrameGrabber(backend="nonexistent")


class TestFrameRecorderDispatch:
    def test_av_recorder_kwargs_filtered(self):
        with patch.object(pyglvideo, "AV_AVAILABLE", True), \
             patch.object(pyglvideo, "FrameRecorderAV", create=True) as mock_cls:
            mock_cls.return_value = MagicMock()
            pyglvideo.FrameRecorder("out.mp4", 1920, 1080, backend="av",
                                    codec="h264", fps=30, bogus="x")
            args, kwargs = mock_cls.call_args
            assert args == ("out.mp4", 1920, 1080)
            assert kwargs == {"codec": "h264", "fps": 30}
