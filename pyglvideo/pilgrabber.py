import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import fractions
import math

import numpy as np
from PIL import Image

from .common import FrameInfo, parse_fps


class FrameGrabberPIL(object):
    """Single-image reader with the FrameGrabberAV contract.

    Loads one image and presents it as a constant-frame-rate stream of
    identical frames (to feed the GL pipeline with a still image).

    Args:
        fps: frame rate of the fake stream (any form accepted by
            :func:`common.parse_fps`); default 30000/1001.
        framecount: number of frames the image stands for; default 65535.
    """

    DEFAULT_FPS = fractions.Fraction(30000, 1001)
    DEFAULT_FRAMECOUNT = 65535

    def __init__(self, **kwargs):
        self.backend = 'pil'
        self.name = None
        self._fps_kw = kwargs.get('fps', None)
        self._framecount_kw = kwargs.get('framecount', None)
        self._reset_state()

    def _reset_state(self):
        """Reset all per-file state to its pre-load value."""
        self.width = None
        self.height = None
        self._frames_per_sec = None
        self.frame_info = FrameInfo(pts=-1, time_base=fractions.Fraction(0, 1),
                                    duration=-1, key=0)
        self.first_pts = -1
        self.decoded = None
        self.eos = True
        self.error = None
        self.px_format = None
        self._planes = None
        self._image = None
        self._num_frames = None
        self._duration = None

    def close(self):
        """Release the image. Safe to call more than once."""
        if self._image is not None:
            self._image.close()
        self._reset_state()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _require_loaded(self):
        if self._image is None:
            raise RuntimeError("no file loaded; call load() first")

    def load(self, filename, **kwargs):
        """Open ``filename``; ``fps``/``framecount`` kwargs override the
        constructor ones. On error the state is reset before raising."""
        self.close()
        self.name = filename
        try:
            self._image = Image.open(filename)
            self._image.load()
            self.width, self.height = self._image.size
            self._planes = [np.array(self._image.convert('RGB'))]
            self.decoded = self._planes[0]
            self.px_format = 'rgb'
            fps = kwargs.get('fps', self._fps_kw)
            self._frames_per_sec = parse_fps(fps) if fps is not None else self.DEFAULT_FPS
            framecount = kwargs.get('framecount', self._framecount_kw)
            self._num_frames = int(framecount) if framecount is not None else self.DEFAULT_FRAMECOUNT
            self._duration = fractions.Fraction(self._num_frames, 1) / self._frames_per_sec
            self.frame_info = FrameInfo(pts=0, time_base=1 / self._frames_per_sec,
                                        duration=1, key=1)
            self.first_pts = 0
            self.eos = False
        except Exception:
            self.close()
            raise

    @property
    def frames_per_sec(self):
        """Frame rate as ``fractions.Fraction``, or ``None`` if unknown."""
        return self._frames_per_sec

    @property
    def movieduration(self):
        """Duration in seconds as ``fractions.Fraction``, or ``None``."""
        self._require_loaded()
        return self._duration

    @property
    def movieposition(self):
        """Position of the current frame in seconds (``Fraction``), or
        ``None`` if no frame is loaded."""
        if self.frame_info.pts < 0 and self.decoded is None:
            return None
        return (self.frame_info.pts - self.first_pts) * self.frame_info.time_base

    @property
    def movieidx(self):
        """Index of the current frame, or ``None`` if unknown."""
        position = self.movieposition
        if self.frames_per_sec is None or position is None:
            return None
        return round(position * self.frames_per_sec)

    @property
    def frameduration(self):
        """Duration of one frame in seconds (``Fraction``), or ``None``."""
        if not self.frames_per_sec:
            return None
        return 1 / self.frames_per_sec

    @property
    def planes(self):
        """Planes of the current frame; an empty tuple if none is loaded."""
        return tuple(self._planes) if self._planes is not None else ()

    @property
    def rgb(self):
        """The single packed rgb plane (used by GLBridgeOneshot)."""
        return self._planes[0] if self._planes else None

    def position_from_index(self, idx):
        """Time in seconds of frame ``idx`` (``Fraction``), or ``None``."""
        if not self.frames_per_sec:
            return None
        return idx / self.frames_per_sec

    def seek(self, seek_time_sec=0.0, exact_frame=True, max_frame_delta=30):
        """Seek to the first frame at or after ``seek_time_sec``, clamped to
        the last frame. Returns True."""
        self._require_loaded()
        seek_time = max(fractions.Fraction(0),
                        fractions.Fraction(seek_time_sec).limit_denominator(1000000))
        idx = min(self._num_frames - 1,
                  max(0, math.ceil(seek_time * self._frames_per_sec)))
        self.frame_info = FrameInfo(pts=idx, time_base=1 / self._frames_per_sec,
                                    duration=1, key=1)
        self.eos = False
        return True

    def readframe(self):
        """Advance one (identical) frame. Returns True, or False (with
        ``eos`` set) past the last frame."""
        self._require_loaded()
        if self.eos:
            return False
        if self.frame_info.pts >= self._num_frames - 1:
            self.eos = True
            return False
        self.frame_info = FrameInfo(pts=self.frame_info.pts + 1,
                                    time_base=self.frame_info.time_base,
                                    duration=1, key=1)
        return True
