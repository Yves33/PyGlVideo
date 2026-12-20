import fractions

from pyglvideo.common import FrameInfo


def test_seconds_property():
    fi = FrameInfo(pts=90000, time_base=fractions.Fraction(1, 90000))
    assert fi.seconds == 1.0


def test_seconds_zero():
    fi = FrameInfo(pts=0, time_base=fractions.Fraction(1, 30))
    assert fi.seconds == 0.0


def test_repr_contains_key_fields():
    fi = FrameInfo(pts=3000, time_base=fractions.Fraction(1, 30000), duration=1001, key=1)
    r = repr(fi)
    assert "pts : 3000" in r
    assert "key : 1" in r
    assert "0.1" in r  # 3000 * 1/30000 = 0.1 s
