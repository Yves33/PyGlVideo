import fractions
import re
from dataclasses import dataclass

#: Standard frame rates addressable by 2-decimal string key (e.g. '29.97').
ffps = {
    '23.98': fractions.Fraction(24000, 1001),
    '24.00': fractions.Fraction(90000, 3750),
    '25.00': fractions.Fraction(90000, 3600),
    '29.97': fractions.Fraction(30000, 1001),
    '30.00': fractions.Fraction(90000, 3000),
    '47.95': fractions.Fraction(48000, 1001),
    '50.00': fractions.Fraction(90000, 1800),
    '59.94': fractions.Fraction(60000, 1001),
    '60.00': fractions.Fraction(60000, 1000),
    '119.88': fractions.Fraction(120000, 1001),
    '120.00': fractions.Fraction(120000, 1000),
}


def parse_fps(fps):
    """Parse a frame rate into an exact ``fractions.Fraction``.

    Accepts a ``fractions.Fraction`` (passthrough), a table key string
    ('29.97', '50.00', ... see ``ffps``), a 'num:den' ratio string
    ('30000:1001'), or a float/int matching a table key by 2-decimal
    rounding. Raises ValueError on anything else.
    """
    if isinstance(fps, fractions.Fraction):
        return fps
    if isinstance(fps, str):
        if fps in ffps:
            return ffps[fps]
        if ':' in fps:
            num, den = fps.split(':')
            try:
                return fractions.Fraction(int(num), int(den))
            except (ValueError, ZeroDivisionError):
                raise ValueError(f"Invalid fps ratio {fps!r}") from None
        raise ValueError(f"Unknown fps {fps!r}: not a table key or 'num:den' ratio")
    if isinstance(fps, (float, int)) and not isinstance(fps, bool):
        key = f"{fps:.2f}"
        if key in ffps:
            return ffps[key]
        raise ValueError(f"fps {fps!r} does not match any known standard rate")
    raise ValueError(f"Cannot interpret fps {fps!r} (got {type(fps).__name__})")


#: AV/ffmpeg encoder-option key -> VALI/NVENC encoder-option key
_AV2VALI_KEY = {
    'tune': 'tuning_info',
    'g': 'gop',
}
#: ffmpeg ``-tune`` value -> VALI ``tuning_info`` value
_AV2VALI_TUNE = {
    'hq': 'high_quality',
    'uhq': 'high_quality',
    'll': 'low_latency',
    'ull': 'ultra_low_latency',
    'lossless': 'lossless',
}
#: AV-only keys with no VALI encoder equivalent; dropped by avopt2valiopt.
#: ``pixel_format`` is consumed by FrameRecorderAV itself, ``crf``/``cq``
#: have no NVENC counterpart (use ``bitrate`` instead).
_AV_ONLY_KEYS = {'pixel_format', 'crf', 'cq'}


def avopt2valiopt(d: dict) -> dict:
    """Translate an AV/ffmpeg encoder-options dict to VALI/NVENC naming.

    Lets a single canonical options dict be written once in AV/ffmpeg terms
    and reused for the VALI backend. Mapping:

    - ``tune``    -> ``tuning_info`` (hq->high_quality, ll->low_latency,
      ull->ultra_low_latency, lossless->lossless)
    - ``g``       -> ``gop`` (value unchanged)
    - ``preset``  -> ``preset`` (``p4`` -> ``P4``; NVENC P1..P7)
    - ``profile`` -> ``profile`` (unchanged; nvenc value sets overlap:
      hevc main/main10/rext, h264 main/high)
    - ``bitrate`` -> ``bitrate`` (unchanged; both accept '10M' style)
    - ``pixel_format`` / ``crf`` / ``cq`` are dropped (no VALI equivalent)

    Unknown keys pass through unchanged. The input dict is not mutated.
    """
    out = {}
    for k, v in d.items():
        if k in _AV_ONLY_KEYS:
            continue
        nk = _AV2VALI_KEY.get(k, k)
        if k == 'preset' and isinstance(v, str) and re.fullmatch(r'[pP]\d+', v):
            v = v.upper()
        elif k == 'tune':
            v = _AV2VALI_TUNE.get(str(v).lower(), v)
        out[nk] = v
    return out


class FrameInfo(object):
    def __init__(self,pts:int,time_base:fractions.Fraction,duration:int=-1,key=0):
        self.pts=pts
        self.duration=duration
        self.time_base=time_base
        self.key=key

    @property
    def seconds(self):
        return float(self.pts*self.time_base)
    
    def __repr__(self):
        return f"FrameInfo@{self.seconds} | pts : {self.pts} | time_base : {self.time_base} | key : {self.key}"