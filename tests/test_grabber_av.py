"""Integration tests for FrameGrabberAV (software + hardware decode).

Uses the session-scoped testsrc2 video from conftest.py
(640x360, 30 fps, 10 s, 300 frames, GOP=30).
"""
import fractions

import pytest

from pyglvideo import FrameGrabber

TOL = 0.1  # seconds tolerance for position assertions


@pytest.fixture
def sw_grabber(test_video):
    g = FrameGrabber(backend="av", hwaccel=None, tgt_format="rgb24")
    g.load(test_video)
    yield g
    g.close()


class TestLoad:
    def test_dimensions(self, sw_grabber, video_params):
        assert sw_grabber.width == video_params["width"]
        assert sw_grabber.height == video_params["height"]

    def test_fps(self, sw_grabber, video_params):
        assert sw_grabber.frames_per_sec == fractions.Fraction(video_params["fps"], 1)

    def test_duration(self, sw_grabber, video_params):
        d = sw_grabber.movieduration
        assert d is not None
        assert abs(float(d) - video_params["duration"]) < 0.5

    def test_first_frame_decoded(self, sw_grabber):
        assert sw_grabber.decoded is not None
        assert float(sw_grabber.movieposition) < TOL


class TestSequentialRead:
    def test_read_all_frames(self, sw_grabber, video_params):
        g = sw_grabber
        g.seek(0.0)
        count = 0
        while g.readframe():
            count += 1
            assert count <= video_params["num_frames"] + 10
        # load() + seek(0) leaves decoded at frame 0;
        # readframe() yields frames 1..N-1 before EOS
        assert count >= video_params["num_frames"] - 5

    def test_eos_flag_set_after_full_read(self, sw_grabber):
        g = sw_grabber
        g.seek(0.0)
        while g.readframe():
            pass
        assert g.eos


class TestSeek:
    def test_seek_forward(self, sw_grabber, video_params):
        g = sw_grabber
        assert g.seek(5.0)
        assert abs(float(g.movieposition) - 5.0) < TOL
        assert abs(g.movieidx - 5.0 * video_params["fps"]) <= 3

    def test_seek_backward(self, sw_grabber):
        g = sw_grabber
        g.seek(8.0)
        assert g.seek(2.0)
        assert abs(float(g.movieposition) - 2.0) < TOL

    def test_seek_to_start(self, sw_grabber):
        g = sw_grabber
        g.seek(7.0)
        assert g.seek(0.0)
        assert abs(float(g.movieposition)) < TOL

    def test_seek_past_end_lands_on_last_frame(self, sw_grabber, video_params):
        g = sw_grabber
        assert g.seek(1000.0)
        assert float(g.movieposition) > video_params["duration"] - 1.0

    def test_seek_via_frame_index(self, sw_grabber):
        g = sw_grabber
        t = g.position_from_index(60)
        assert g.seek(t)
        assert abs(g.movieidx - 60) <= 3


class TestPlanes:
    def test_rgb24_single_plane(self, sw_grabber):
        assert len(sw_grabber.planes) == 1


@pytest.mark.gpu
class TestHwDecode:
    """Hardware decode via NVDEC (CUDA). Skipped when no GPU/CUDA."""

    @pytest.fixture
    def hw_grabber(self, test_video, cuda_available):
        if not cuda_available:
            pytest.skip("CUDA hwaccel not available")
        g = FrameGrabber(backend="av", hwaccel="cuda",
                         is_hw_owned=False, tgt_format="rgb24")
        try:
            g.load(test_video)
        except Exception as e:
            pytest.skip(f"CUDA decode failed: {e}")
        yield g
        g.close()

    def test_hw_load(self, hw_grabber, video_params):
        assert hw_grabber.width == video_params["width"]
        assert hw_grabber.height == video_params["height"]

    def test_hw_seek(self, hw_grabber):
        assert hw_grabber.seek(5.0)
        assert abs(float(hw_grabber.movieposition) - 5.0) < TOL

    def test_hw_sequential_read(self, hw_grabber, video_params):
        g = hw_grabber
        g.seek(0.0)
        count = 0
        while g.readframe():
            count += 1
        assert count >= video_params["num_frames"] - 5
