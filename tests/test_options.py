"""Unit tests for avopt2valiopt (AV/ffmpeg -> VALI/NVENC option-name mapping)."""
from pyglvideo import avopt2valiopt


def test_full_mapping():
    av = {'preset': 'p4', 'tune': 'hq', 'profile': 'main',
          'bitrate': '10M', 'g': '30', 'pixel_format': 'nv12'}
    assert avopt2valiopt(av) == {
        'preset': 'P4',
        'tuning_info': 'high_quality',
        'profile': 'main',
        'bitrate': '10M',
        'gop': '30',
    }


def test_tune_variants():
    assert avopt2valiopt({'tune': 'll'}) == {'tuning_info': 'low_latency'}
    assert avopt2valiopt({'tune': 'ull'}) == {'tuning_info': 'ultra_low_latency'}
    assert avopt2valiopt({'tune': 'lossless'}) == {'tuning_info': 'lossless'}
    assert avopt2valiopt({'tune': 'uhq'}) == {'tuning_info': 'high_quality'}


def test_preset_case_normalised():
    assert avopt2valiopt({'preset': 'p7'}) == {'preset': 'P7'}
    assert avopt2valiopt({'preset': 'P3'}) == {'preset': 'P3'}
    # non-NVENC preset (e.g. libx264 'slow') passes through unchanged
    assert avopt2valiopt({'preset': 'slow'}) == {'preset': 'slow'}


def test_drops_av_only_keys():
    out = avopt2valiopt({'pixel_format': 'nv12', 'crf': '22', 'cq': '22'})
    assert out == {}


def test_unknown_keys_passthrough():
    assert avopt2valiopt({'multipass': '1', 'lookahead': '20'}) == \
           {'multipass': '1', 'lookahead': '20'}


def test_input_not_mutated():
    d = {'preset': 'p4', 'g': '30'}
    avopt2valiopt(d)
    assert d == {'preset': 'p4', 'g': '30'}
