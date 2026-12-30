"""Encode-profile tests that need a live OpenGL context (@pytest.mark.gl).

Pipeline under test, per encode profile (mirrors test_framegrabber.py):
  FBO texture -> CudaBridgeNV12 / CudaBridgeRGB .blit() -> planes
  -> FrameRecorder.putframe(planes) -> file -> FrameGrabberAV decode-verify.

Run headless with:  xvfb-run -a conda run -n videogpu python -m pytest tests/test_encode_gl.py -m gl
Profiles whose bridge target is 'cuda' additionally need real CUDA-GL interop
(NVIDIA GLX, not available under xvfb/llvmpipe) and skip when absent.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.gl

W, H = 320, 180
N_FRAMES = 8


@pytest.fixture(scope="module")
def gl_window():
    try:
        import pyglet
        pyglet.options["shadow_window"] = False
        win = pyglet.window.Window(W, H, visible=False)
    except Exception as e:
        pytest.skip(f"no GL window available (run under xvfb-run): {e}")
    yield win
    win.close()


@pytest.fixture(scope="module")
def cuda_gl_ok(gl_window):
    """True if a CUDA-GL interop context can be created on the current GL context."""
    try:
        import pycuda.driver as cuda
        import pycuda.gl as cudagl
        cuda.init()
        ctx = cudagl.make_context(cuda.Device(0))
        ctx.pop()
        ctx.detach()
        return True
    except Exception:
        return False


def _make_fbo():
    from OpenGL.GL import (GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER, GL_RGBA,
                           GL_RGBA8, GL_TEXTURE_2D, GL_UNSIGNED_BYTE,
                           glBindFramebuffer, glBindTexture, glClear,
                           glClearColor, glFramebufferTexture2D, glGenFramebuffers,
                           glGenTextures, glTexImage2D, glTexParameteri,
                           GL_CLAMP_TO_EDGE, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
                           GL_NEAREST, GL_COLOR_BUFFER_BIT, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
    for p in (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER):
        glTexParameteri(GL_TEXTURE_2D, p, GL_NEAREST)
    for p in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T):
        glTexParameteri(GL_TEXTURE_2D, p, GL_CLAMP_TO_EDGE)
    glBindTexture(GL_TEXTURE_2D, 0)
    fbo = glGenFramebuffers(1)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0)
    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return fbo, tex


def _render_frame(fbo, idx):
    """Fill the FBO with a per-frame solid color (i/N, 0.3, 0.6)."""
    from OpenGL.GL import (GL_COLOR_BUFFER_BIT, GL_FRAMEBUFFER, glBindFramebuffer,
                           glClear, glClearColor, glViewport)
    glBindFramebuffer(GL_FRAMEBUFFER, fbo)
    glViewport(0, 0, W, H)
    glClearColor(idx / N_FRAMES, 0.3, 0.6, 1.0)
    glClear(GL_COLOR_BUFFER_BIT)
    glBindFramebuffer(GL_FRAMEBUFFER, 0)


# encode profiles (mirror test_framegrabber.py), with bridge wiring:
#   bridge: 'nv12' (CudaBridgeNV12) if glconvert else 'rgb' (CudaBridgeRGB)
#   target: 'cuda' if is_hw_owned else 'cpu'
ENC_PROFILES = [
    dict(name="av_h264_nvenc_gl2gpu_nv12", bridge="nv12", target="cuda",
         codec="h264_nvenc", pixel_format="nv12", needs_interop=True),
    dict(name="av_h264_nvenc_gl2cpu_rgb", bridge="rgb", target="cpu",
         codec="h264_nvenc", pixel_format="yuv420p", needs_interop=False),
    dict(name="av_h264_swenc_gl2cpu_rgb", bridge="rgb", target="cpu",
         codec="h264", pixel_format="yuv420p", needs_interop=False),
    dict(name="av_hevc_nvenc_gl2gpu_nv12", bridge="nv12", target="cuda",
         codec="hevc_nvenc", pixel_format="nv12", needs_interop=True),
    dict(name="vali_h264_nvenc_gl2gpu_nv12", backend="vali", bridge="nv12",
         target="cuda", codec="h264", pixel_format="nv12", needs_interop=True),
]


def _params():
    out = []
    for p in ENC_PROFILES:
        marks = [pytest.mark.gl]
        if p["needs_interop"]:
            marks.append(pytest.mark.gpu)
        out.append(pytest.param(p, id=p["name"], marks=marks))
    return out


def _vali_nv12_roundtrip(out_path):
    """gl -> y+uv (cuda) -> FrameRecorderVALI h264 encode, no decode.

    Runs in a subprocess (see __main__ below): VALI's PyNvEncoder retains
    the CUDA primary context, which would make PyAV hwaccel context
    creation fail with Errno 95 in later tests of the pytest process.
    """
    import importlib
    import pyglet
    pyglet.options["shadow_window"] = False
    win = pyglet.window.Window(W, H, visible=False)
    try:
        fbo, tex = _make_fbo()
        from pyglvideo import FrameRecorder
        ## stable or experimental bridge, selected by the parent test process
        mod = importlib.import_module(
            os.environ.get("PYGLVIDEO_TEST_BRIDGE_MOD", "pyglvideo.glbridge"))
        bridge = mod.CudaBridgeNV12(tex, W, H, target="cuda")
        rec = FrameRecorder(out_path, W, H, backend="vali", codec="h264",
                            fps="29.97",
                            options={"preset": "P4", "tuning_info": "high_quality",
                                     "profile": "main", "bitrate": "2M", "gop": "30"})
        try:
            for i in range(N_FRAMES):
                _render_frame(fbo, i)
                bridge.blit()
                rec.putframe(bridge.planes)   # (y, uv) CUDA planes
        finally:
            rec.close()
            bridge.release()
    finally:
        win.close()


@pytest.mark.parametrize("prof", _params())
def test_encode_profile_roundtrip(prof, bridge_mod, gl_window, cuda_gl_ok, tmp_path):
    from pyglvideo import FrameGrabber

    if prof["needs_interop"] and not cuda_gl_ok:
        pytest.skip("CUDA-GL interop not available on this GL context "
                    "(needs NVIDIA GLX, not xvfb/llvmpipe)")

    out = str(tmp_path / f"{prof['name']}.mp4")

    if prof.get("backend") == "vali":
        # subprocess: VALI retains the CUDA primary context (see above);
        # tell the child which bridge implementation to exercise
        env = dict(os.environ, PYGLVIDEO_TEST_BRIDGE_MOD=bridge_mod.__name__)
        r = subprocess.run([sys.executable, os.path.abspath(__file__),
                            "--vali-nv12-roundtrip", out],
                           capture_output=True, text=True, timeout=240, env=env)
        assert r.returncode == 0, \
            f"vali 2-plane roundtrip failed:\n{r.stdout}\n{r.stderr}"
    else:
        from pyglvideo import FrameRecorder

        fbo, tex = _make_fbo()

        if prof["bridge"] == "nv12":
            bridge = bridge_mod.CudaBridgeNV12(tex, W, H, target=prof["target"])
        else:
            bridge = bridge_mod.CudaBridgeRGB(tex, W, H, target=prof["target"])

        # encoder options: nvenc-style for nvenc codecs, sw-style otherwise
        if "nvenc" in prof["codec"]:
            opts = {"pixel_format": prof["pixel_format"], "preset": "p4",
                    "tune": "hq", "bitrate": "2M", "g": "30"}
        else:
            opts = {"pixel_format": prof["pixel_format"], "preset": "ultrafast", "crf": "20"}

        rec = FrameRecorder(out, W, H, backend="av", codec=prof["codec"],
                            fps="29.97", options=opts)
        try:
            for i in range(N_FRAMES):
                _render_frame(fbo, i)
                bridge.blit()
                rec.putframe(bridge.planes)
        finally:
            rec.close()
            bridge.release()

    # decode-verify
    g = FrameGrabber(backend="av", tgt_format="rgb24")
    g.load(out)
    try:
        assert g.width == W and g.height == H
        g.seek(0.0)
        frames = []
        while g.readframe():
            frames.append(g.decoded.to_ndarray())
        assert len(frames) >= N_FRAMES - 2, f"decoded {len(frames)} of {N_FRAMES}"
        # first frame should be reddish (clear color 0, 0.3, 0.6): R low, B high
        f0 = frames[0].astype(np.float32) / 255.0
        r, gg, b = f0[..., 0].mean(), f0[..., 1].mean(), f0[..., 2].mean()
        assert b > r + 0.1, f"expected blue-ish frame, got R={r:.2f} G={gg:.2f} B={b:.2f}"
        assert abs(gg - 0.3) < 0.15, f"green channel off: {gg:.2f}"
    finally:
        g.close()


def _mk_player_texture():
    from OpenGL.GL import (GL_CLAMP_TO_EDGE, GL_NEAREST, GL_RGBA, GL_RGBA8,
                           GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                           GL_TEXTURE_MIN_FILTER, GL_TEXTURE_WRAP_S,
                           GL_TEXTURE_WRAP_T, GL_UNSIGNED_BYTE,
                           glBindTexture, glGenTextures,
                           glTexImage2D, glTexParameteri)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
    for p in (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER):
        glTexParameteri(GL_TEXTURE_2D, p, GL_NEAREST)
    for p in (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T):
        glTexParameteri(GL_TEXTURE_2D, p, GL_CLAMP_TO_EDGE)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex


def _read_texture(tex):
    from OpenGL.GL import (GL_RGBA, GL_TEXTURE_2D, GL_UNSIGNED_BYTE,
                           glBindTexture, glGetTexImage)
    buf = np.zeros((H, W, 4), np.uint8)
    glBindTexture(GL_TEXTURE_2D, tex)
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, buf.ctypes.data)
    glBindTexture(GL_TEXTURE_2D, 0)
    return buf


class _FakePlayer:
    def __init__(self, planes, w=W, h=H):
        self.planes = planes
        self.width = w
        self.height = h


@pytest.mark.parametrize("planes,expect_path,check", [
    pytest.param(
        [np.full((H, W), 128, np.uint8),
         np.stack([np.full((H // 2, W // 2), 128, np.uint8),
                   np.full((H // 2, W // 2), 240, np.uint8)], axis=-1)
              .reshape(H // 2, W)],   ## interleaved (u,v) rows, W bytes each
        "GLBridgeNV12", "red"),
    pytest.param(
        [np.full((H, W), 128, np.uint8),
         np.full((H // 2, W // 2), 128, np.uint8),
         np.full((H // 2, W // 2), 240, np.uint8)],
        "GLBridgeYUV420", "red"),
    pytest.param(
        [np.tile(np.array([[[200, 30, 30]]], np.uint8), (H, W, 1))],
        "GLBridgeRGB", "exact"),
    pytest.param(
        [np.tile(np.array([[[200, 30, 30]]], np.uint8), (H, W + 8, 1))[:, :W, :]],
        "GLBridgeRGB", "exact", id="rgb_padded_rows"),
])
def test_glbridge_display_blit(bridge_mod, gl_window, planes, expect_path, check):
    """Display-side GLBridge: planes -> player_texture, read back and check.

    Covers the composite-shader paths (nv12 / yuv420) and the direct rgb
    upload, for both the stable and the experimental module. CPU planes only,
    so no CUDA-GL interop is needed.
    """
    tex = _mk_player_texture()
    b = bridge_mod.GLBridge(_FakePlayer(planes), player_texture=tex)
    try:
        b.blit()
        assert b.path == expect_path, f"{b.path} != {expect_path}"
        assert b.numplanes == len(planes)
        px = _read_texture(tex)[H // 2, W // 2].astype(np.int32)
        if check == "red":
            ## v=240 -> r = y + 1.14*(v-0.5) well above b = y + 2.03*(u-0.5)
            assert px[0] > px[2] + 40, f"expected reddish pixel, got {px}"
        else:
            assert abs(px[0] - 200) <= 2 and abs(px[1] - 30) <= 2 and abs(px[2] - 30) <= 2, \
                f"rgb passthrough off: {px}"
    finally:
        b.release()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--vali-nv12-roundtrip":
        ## not installed as a package: make the repo root importable
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _vali_nv12_roundtrip(sys.argv[2])
