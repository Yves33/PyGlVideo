"""Shared fixtures for the pyglvideo test suite.

Generates a testsrc2 video once per session via the ffmpeg CLI:
  640x360, 30 fps, 10 s = 300 frames, GOP=30 (keyframe every 1 s).
testsrc2 burns in a running timestamp with ms resolution, so no extra
filters or font dependencies are needed.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

FFMPEG = shutil.which("ffmpeg")

TEST_WIDTH = 640
TEST_HEIGHT = 360
TEST_FPS = 30
TEST_DURATION = 10                    # seconds
TEST_NUM_FRAMES = TEST_FPS * TEST_DURATION   # 300
TEST_GOP = 30                         # keyframe interval in frames


def _generate_testsrc2(path: Path):
    assert FFMPEG is not None, "ffmpeg CLI required to generate the testsrc2 test video"
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi",
        "-i", f"testsrc2=size={TEST_WIDTH}x{TEST_HEIGHT}:rate={TEST_FPS}:duration={TEST_DURATION}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-g", str(TEST_GOP),
        "-crf", "20",
        "-preset", "ultrafast",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)


@pytest.fixture(scope="session")
def test_video(tmp_path_factory):
    """Session-scoped testsrc2 mp4 path."""
    if FFMPEG is None:
        pytest.skip("ffmpeg CLI not on PATH; cannot generate testsrc2 video")
    d = tmp_path_factory.mktemp("testdata")
    p = d / "testsrc2.mp4"
    _generate_testsrc2(p)
    return str(p)


@pytest.fixture(scope="session")
def video_params():
    return {
        "width": TEST_WIDTH,
        "height": TEST_HEIGHT,
        "fps": TEST_FPS,
        "duration": TEST_DURATION,
        "num_frames": TEST_NUM_FRAMES,
    }


@pytest.fixture(scope="session")
def cuda_available() -> bool:
    try:
        from av.codec.hwaccel import hwdevices_available
        return "cuda" in hwdevices_available()
    except Exception:
        return False


@pytest.fixture(scope="session")
def cuda_ctx():
    """Create a session-wide CUDA primary context (needed by the VALI decoder).

    PyAV's HWAccel creates its own context, but VALI's PyDecoder requires one
    to already be current on the calling thread. Returns None if unavailable.
    """
    try:
        import pycuda.driver as cuda
        cuda.init()
        ctx = cuda.Device(0).make_context()
        yield ctx
        ctx.pop()
    except Exception:
        yield None


@pytest.fixture(params=["pyglvideo.glbridge", "pyglvideo.experimental.glbridge"],
                ids=["stable", "experimental"])
def bridge_mod(request):
    """The glbridge implementation under test: stable or experimental.

    Bridge tests take this fixture so both implementations are exercised;
    GL-encode subprocesses select the same module via PYGLVIDEO_TEST_BRIDGE_MOD.
    """
    import importlib
    return importlib.import_module(request.param)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: requires NVIDIA GPU with CUDA/NVDEC")
    config.addinivalue_line("markers", "gl: requires an active OpenGL context")
