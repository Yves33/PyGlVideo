"""Decode-profile matrix — mirrors the profiles defined in test_framegrabber.py.

Each profile is a (backend, kwargs) combination that must produce a specific
plane layout after load. For every profile we assert:
  - plane count matches the documented layout
  - each plane's device (CPU vs CUDA) matches is_hw_owned, via __gl_unpack__
  - px_format is set
  - seek still works after reading frames
"""
import pytest

from pyglvideo import FrameGrabber

# name -> {backend, kwargs..., expected_planes, gpu, xfail}
PROFILES = [
    # --- AV backend ---
    dict(name="av_swdec_cpu2gl_yuv420p", backend="av",
         kwargs=dict(hwaccel=None, is_hw_owned=False, tgt_format=None),
         planes=3, gpu=False),                       # sw decode -> yuv420p, 3 CPU planes
    dict(name="av_nvdec_cpu2gl_nv12", backend="av",
         kwargs=dict(hwaccel="cuda", is_hw_owned=False, tgt_format=None),
         planes=2, gpu=True),                        # nvdec -> CPU, y+uv = 2 planes
    dict(name="av_nvdec_gpu2gl_nv12", backend="av",
         kwargs=dict(hwaccel="cuda", is_hw_owned=True, tgt_format=None),
         planes=2, gpu=True),                        # nvdec -> GPU, y+uv as 2 CUDA planes (PyAV 17)

    # --- VALI backend ---
    dict(name="vali_nvdec_gpu2gl_yuv420p", backend="vali",
         kwargs=dict(is_hw_owned=True, tgt_format="yuv420p"),
         planes=3, gpu=True),
    dict(name="vali_nvdec_gpu2gl_rgb", backend="vali",
         kwargs=dict(is_hw_owned=True, tgt_format="rgb"),
         planes=1, gpu=True),
    dict(name="vali_nvdec_gpu2gl_nv12", backend="vali",
         kwargs=dict(is_hw_owned=True, tgt_format="nv12"),
         planes=1, gpu=True),   # was "crashes" in old demo — actually a _detect heuristic bug (fixed)
    dict(name="vali_nvdec_cpu2gl_nv12", backend="vali",
         kwargs=dict(is_hw_owned=False, tgt_format="nv12"),
         planes=2, gpu=True),
    dict(name="vali_nvdec_cpu2gl_rgb", backend="vali",
         kwargs=dict(is_hw_owned=False, tgt_format="rgb"),
         planes=1, gpu=True),
]


def _params():
    out = []
    for p in PROFILES:
        marks = []
        if p["gpu"]:
            marks.append(pytest.mark.gpu)
        if p.get("xfail"):
            # run=False: known segfault/crash — don't execute, just report
            marks.append(pytest.mark.xfail(reason=p["xfail"], run=False, strict=False))
        out.append(pytest.param(p, id=p["name"], marks=marks))
    return out


@pytest.mark.parametrize("profile", _params())
def test_decode_profile(profile, test_video, cuda_available, cuda_ctx, bridge_mod):
    if profile["gpu"]:
        if not cuda_available:
            pytest.skip("CUDA not available")
        if cuda_ctx is None:
            pytest.skip("could not create CUDA context")

    g = FrameGrabber(backend=profile["backend"], **profile["kwargs"])
    try:
        g.load(test_video)
        assert g.decoded is not None, f"{profile['name']}: no frame decoded after load"

        planes = g.planes
        assert len(planes) == profile["planes"], (
            f"{profile['name']}: expected {profile['planes']} planes, "
            f"got {len(planes)} (px_format={g.px_format})"
        )
        assert g.px_format, f"{profile['name']}: px_format not set"

        expect_device = 2 if profile["kwargs"].get("is_hw_owned") else 1
        for i, p in enumerate(planes):
            info = bridge_mod.__gl_unpack__(p)
            assert info.device_type == expect_device, (
                f"{profile['name']} plane {i}: expected device_type "
                f"{expect_device}, got {info.device_type}"
            )

        # seek must still work on this profile
        assert g.seek(2.0), f"{profile['name']}: seek(2.0) failed"
        assert abs(float(g.movieposition) - 2.0) < 0.2, (
            f"{profile['name']}: after seek(2.0) position={float(g.movieposition)}"
        )
    finally:
        g.close()
