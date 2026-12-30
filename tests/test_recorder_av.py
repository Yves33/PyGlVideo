"""Encode smoke tests for FrameRecorderAV (NVENC). Requires a GPU."""
import numpy as np
import pytest

from pyglvideo import FrameGrabber, FrameRecorder

# canonical AV-named options (mirrors test_framegrabber.av_enc_options)
AV_ENC = {'preset': 'p4', 'tune': 'hq', 'profile': 'main',
          'bitrate': '10M', 'g': '30', 'pixel_format': 'yuv420p'}


@pytest.mark.gpu
def test_bitrate_applied_to_stream(tmp_path, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA not available")
    out = str(tmp_path / "out.mp4")
    rec = FrameRecorder(out, 320, 180, backend="av", codec="hevc_nvenc",
                        fps="29.97", options=dict(AV_ENC))
    try:
        assert rec._stream.bit_rate == 10_000_000  # '10M' -> 10,000,000 bits/s
    finally:
        rec.close()


@pytest.mark.gpu
def test_nvenc_encode_roundtrip(tmp_path, cuda_available):
    if not cuda_available:
        pytest.skip("CUDA not available")
    out = str(tmp_path / "out.mp4")
    rec = FrameRecorder(out, 320, 180, backend="av", codec="hevc_nvenc",
                        fps="29.97", options=dict(AV_ENC))
    frame = np.zeros((180, 320, 3), np.uint8)
    for i in range(30):
        frame[:] = (i * 8 % 256, 128, 255 - i * 8 % 256)
        rec.putframe((frame,))
    rec.close()

    g = FrameGrabber(backend="av", tgt_format="rgb24")
    g.load(out)
    try:
        assert g.width == 320 and g.height == 180
        g.seek(0.0)
        n = 0
        while g.readframe():
            n += 1
        assert n >= 25  # 30 encoded, allow a little slack
    finally:
        g.close()
