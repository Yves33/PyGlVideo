import fractions

import pytest

from pyglvideo.avrecorder import _parse_bitrate, _parse_fps


class TestParseFps:
    @pytest.mark.parametrize("s,expected", [
        ("23.98", fractions.Fraction(24000, 1001)),
        ("25.00", fractions.Fraction(25, 1)),
        ("29.97", fractions.Fraction(30000, 1001)),
        ("30.00", fractions.Fraction(30, 1)),
        ("60.00", fractions.Fraction(60, 1)),
    ])
    def test_table_keys(self, s, expected):
        assert _parse_fps(s) == expected

    def test_ratio_string(self):
        assert _parse_fps("30000:1001") == fractions.Fraction(30000, 1001)

    def test_fraction_passthrough(self):
        f = fractions.Fraction(25, 1)
        assert _parse_fps(f) is f

    def test_float_matching_table(self):
        assert _parse_fps(29.97) == fractions.Fraction(30000, 1001)
        assert _parse_fps(25) == fractions.Fraction(25, 1)

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError):
            _parse_fps("notafps")

    def test_unknown_float_raises(self):
        with pytest.raises(ValueError):
            _parse_fps(12.34)

    def test_bad_type_raises(self):
        with pytest.raises(ValueError):
            _parse_fps([1, 2, 3])


class TestParseBitrate:
    def test_none(self):
        assert _parse_bitrate(None) is None

    def test_int_passthrough(self):
        assert _parse_bitrate(10_000_000) == 10_000_000

    def test_float(self):
        assert _parse_bitrate(5_000_000.0) == 5_000_000

    @pytest.mark.parametrize("s,expected", [
        ("8000K", 8_000_000),
        ("10M", 10_000_000),
        ("1G", 1_000_000_000),
        ("1.5G", 1_500_000_000),
        ("500k", 500_000),
    ])
    def test_suffixes(self, s, expected):
        assert _parse_bitrate(s) == expected

    def test_zero_raises(self):
        with pytest.raises(ValueError):
            _parse_bitrate(0)

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            _parse_bitrate("-5M")

    def test_unparseable_string_raises(self):
        with pytest.raises(ValueError):
            _parse_bitrate("abc")

    def test_bad_type_raises(self):
        with pytest.raises(TypeError):
            _parse_bitrate(["10M"])
