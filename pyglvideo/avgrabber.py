"""Frame-accurate video frame grabber built on PyAV.

Requires PyAV >= 14 (``av.codec.hwaccel`` and ``Frame.duration``).

Typical use::

    with FrameGrabberAV(tgt_format='rgb24') as grabber:
        grabber.load('clip.mp4')
        if grabber.seek(12.5):
            frame = grabber.decoded
            print(grabber.movieidx, grabber.movieposition)
"""
import fractions
import logging

import av
from av.codec.hwaccel import HWAccel, hwdevices_available

from .common import FrameInfo

logger = logging.getLogger(__name__)


class FrameGrabberAV(object):
    """Sequential and random-access video frame reader.

    Positions are expressed in seconds relative to the first decoded frame
    (``first_pts``), so ``0`` is always the first frame of the video stream.

    Public state (valid after a successful :meth:`load`):

    * ``width`` / ``height``: frame size in pixels.
    * ``frames_per_sec``: ``fractions.Fraction`` or ``None`` if unknown.
    * ``frame_info``: :class:`FrameInfo` of the current frame (``decoded``).
    * ``first_pts``: pts, in stream time base, of the first video frame.
    * ``decoded``: the current ``av.VideoFrame`` (after ``tgt_format``
      conversion, if any), or ``None`` if no frame has been decoded.
    * ``eos``: ``True`` once the end of the stream was reached or decoding
      failed. It is reset by every container seek.
    * ``error``: the ``FFmpegError`` that stopped decoding, or ``None``.
      Lets callers tell a corrupt file from a normal end of stream.
    * ``px_format``: pixel format name of the first decoded frame.

    Args:
        hwaccel: Name of a hardware device type (e.g. ``'cuda'``). If the
            device is not available a warning is logged and software
            decoding is used.
        tgt_format: If set, every decoded frame is converted to this pixel
            format via ``VideoFrame.reformat``.
        is_hw_owned: Passed to ``HWAccel``. Only meaningful for ``'cuda'``;
            ignored (with a warning) for other devices.
        raise_on_error: If ``True``, decode errors are re-raised from
            :meth:`readframe` / :meth:`seek`. If ``False`` (default) they are
            logged, stored in ``error`` and treated as end of stream.
        device: CUDA device index for hardware decoding. Only meaningful for
            ``hwaccel='cuda'``; ignored for software decoding and other
            device types. Defaults to 0.

    Raises:
        TypeError: On unrecognized keyword arguments.
    """

    #: Maximum number of frames decoded forward after a seek to land on the
    #: requested frame. Must exceed the largest GOP size you expect.
    SEEK_READAHEAD_LIMIT = 1000

    def __init__(self, hwaccel=None, tgt_format=None, is_hw_owned=False,
                 raise_on_error=False, device=0):
        self.hwaccel = hwaccel
        self.tgt_format = tgt_format
        if is_hw_owned and hwaccel != 'cuda':
            logger.warning("is_hw_owned is only supported with hwaccel='cuda'; ignoring")
            is_hw_owned = False
        self.is_hw_owned = bool(is_hw_owned)
        self.raise_on_error = raise_on_error
        self.device = device
        self.backend = 'av'
        self.name = None
        self._reset_state()

    ## ------------------------------------------------------------------
    ## lifecycle
    ## ------------------------------------------------------------------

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
        self._container = None
        self._video = None
        self._audio = None
        self._frames = None

    def close(self):
        """Release the decoder and close the container.

        Safe to call more than once. Called automatically by :meth:`load`
        (when re-loading) and by the context manager.
        """
        if self._frames is not None:
            self._frames.close()
        if self._container is not None:
            self._container.close()
        self._reset_state()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _require_loaded(self):
        if self._container is None or self._frames is None:
            raise RuntimeError("no file loaded; call load() first")

    def load(self, filename, **kwargs):
        """Open ``filename``, decode its first frame and rewind to it.

        Any previously loaded file is closed first. Extra keyword arguments
        are passed to ``av.open``.

        Raises:
            ValueError: If the file has no video stream or no decodable
                video frame. The container is closed before raising.
        """
        self.close()
        self.name = filename

        hwaccel = None
        if self.hwaccel:
            if self.hwaccel in hwdevices_available():
                hwaccel = HWAccel(device_type=self.hwaccel,
                                  device=self.device,
                                  allow_software_fallback=False,
                                  is_hw_owned=self.is_hw_owned)
            else:
                logger.warning("hwaccel %r not available; falling back to software "
                               "decoding of %r", self.hwaccel, filename)
        if hwaccel is not None:
            container = av.open(filename, hwaccel=hwaccel, **kwargs)
        else:
            container = av.open(filename, **kwargs)

        self._container = container
        try:
            if not container.streams.video:
                raise ValueError("no video stream in %r" % filename)
            self._video = container.streams.video[0]
            try:
                self._audio = container.streams.audio[0]
            except IndexError:
                self._audio = None
            self._video.thread_type = 'AUTO'
            self.width = self._video.width
            self.height = self._video.height
            self._frames_per_sec = self._video.base_rate or self._video.average_rate
            self.frame_info = FrameInfo(pts=-1, time_base=self._video.time_base,
                                        duration=-1, key=0)
            self._restart_frames()
            ## decode the first frame BEFORE any seeking so first_pts is real
            if not self.readframe():
                raise ValueError("no decodable video frame in %r" % filename)
            self.first_pts = self.frame_info.pts
            self.px_format = self.decoded.format.name
            ## the real frame size can differ from the codec context's
            self.width = self.decoded.width
            self.height = self.decoded.height
            self.seek(0.0)
        except Exception:
            self.close()
            raise

    ## ------------------------------------------------------------------
    ## decoding
    ## ------------------------------------------------------------------

    def _frame_duration_pts(self):
        """Nominal frame duration in stream time-base ticks, or -1 if unknown."""
        tb = self._video.time_base if self._video else None
        fps = self.frames_per_sec
        if tb and fps:
            return round(1 / (fps * tb))
        return -1

    def _synthesize_pts(self):
        """Best-effort pts for a frame that carries neither pts nor dts."""
        prev = self.frame_info
        if prev.pts < 0:
            return 0
        step = prev.duration if prev.duration and prev.duration > 0 else 1
        return prev.pts + step

    def _make_frame_info(self, frame):
        """Build a FrameInfo for ``frame`` without touching ``self.frame_info``."""
        pts = frame.pts
        if pts is None:
            pts = getattr(frame, 'dts', None)
        if pts is None:
            pts = self._synthesize_pts()
        duration = getattr(frame, 'duration', None)
        if not duration:                    ## None and 0 both mean "unknown"
            duration = self._frame_duration_pts()
        return FrameInfo(pts=pts,
                         time_base=frame.time_base or self._video.time_base,
                         duration=duration,
                         key=frame.key_frame)

    def _frameiter(self):
        """Yield ``(frame, FrameInfo)`` pairs from the container's current
        demux position.

        On a decode error the error is stored in ``self.error`` and ``eos``
        is set; the error is re-raised only if ``raise_on_error`` is true.
        """
        try:
            for frame in self._container.decode(video=0):
                yield frame, self._make_frame_info(frame)
        except Exception as e:
            logger.error("decode error in %r: %s", self.name, e)
            self.error = e
            self.eos = True
            if self.raise_on_error:
                raise

    def _restart_frames(self):
        """Recreate the decode iterator and clear ``eos`` / ``error``.

        Required after every container seek, because the iterator must
        reflect the container's current demux position.
        """
        if self._frames is not None:
            self._frames.close()
        self.eos = False
        self.error = None
        self._frames = self._frameiter()

    def readframe(self):
        """Decode the next frame into ``self.decoded``.

        Returns:
            ``True`` if a frame was decoded; ``False`` at end of stream (or
            on a decode error when ``raise_on_error`` is false). In the
            ``False`` case ``decoded`` and ``frame_info`` still describe the
            last valid frame, or ``None`` / the initial value if no frame was
            ever decoded.

        ``decoded`` and ``frame_info`` are updated together, only after any
        ``tgt_format`` conversion has succeeded.
        """
        self._require_loaded()
        try:
            frame, info = next(self._frames)
        except StopIteration:
            self.eos = True
            return False
        decoded = frame.reformat(format=self.tgt_format) if self.tgt_format else frame
        self.decoded = decoded
        self.frame_info = info
        return True

    ## ------------------------------------------------------------------
    ## properties
    ## ------------------------------------------------------------------

    @property
    def frames_per_sec(self):
        """Frame rate as ``fractions.Fraction``, or ``None`` if unknown."""
        return self._frames_per_sec

    @property
    def movieduration(self):
        """Duration in seconds as ``fractions.Fraction``, or ``None`` if the
        container and the video stream both report no duration."""
        self._require_loaded()
        if self._container.duration is not None:
            return fractions.Fraction(self._container.duration, av.time_base)
        if self._video.duration is not None and self._video.time_base:
            return self._video.duration * self._video.time_base
        return None

    @property
    def movieposition(self):
        """Position of the current frame in seconds relative to the first
        frame, as ``fractions.Fraction``; ``None`` if no frame is decoded."""
        if self.frame_info.pts < 0 and self.decoded is None:
            return None
        return (self.frame_info.pts - self.first_pts) * self.frame_info.time_base

    @property
    def movieidx(self):
        """Index of the current frame, or ``None`` if the frame rate or the
        position is unknown. Assumes a constant frame rate (consistent with
        avidemux / ffmpeg output); unreliable for variable-frame-rate files."""
        position = self.movieposition
        if self.frames_per_sec is None or position is None:
            return None
        return round(position * self.frames_per_sec)

    @property
    def frameduration(self):
        """Duration of one frame in seconds as ``fractions.Fraction``, or
        ``None`` if the frame rate is unknown."""
        if not self.frames_per_sec:
            return None
        return 1 / self.frames_per_sec

    @property
    def planes(self):
        """Planes of the current frame; an empty tuple if none is decoded."""
        return self.decoded.planes if self.decoded is not None else ()

    def position_from_index(self, idx):
        """Time in seconds of frame ``idx`` (``Fraction``), or ``None`` if the
        frame rate is unknown. Assumes a constant frame rate."""
        if not self.frames_per_sec:
            return None
        return idx / self.frames_per_sec

    ## ------------------------------------------------------------------
    ## seeking
    ## ------------------------------------------------------------------

    def _needs_container_seek(self, target_pts, max_frame_delta):
        """Decide whether ``target_pts`` is too far from the current frame to
        be reached by decoding alone."""
        cur = self.frame_info
        if cur.pts < 0:
            return True
        dur = cur.duration if cur.duration and cur.duration > 0 else self._frame_duration_pts()
        if dur <= 0:
            return True                     ## no usable frame duration: be safe
        if target_pts < cur.pts - dur:      ## target is behind the current frame
            return True
        return target_pts - cur.pts > max_frame_delta * dur   ## too far ahead

    def seek(self, seek_time_sec=0.0, exact_frame=True, max_frame_delta=30):
        """Seek to the first frame at or after ``seek_time_sec``.

        Seeking to absolute frame numbers is not supported by any known
        format, so the target is converted to the stream's time base, the
        container is seeked to the preceding keyframe, and frames are decoded
        forward until the target is reached.

        Args:
            seek_time_sec: Target time in seconds, relative to the first
                frame (``int``, ``float`` or ``Fraction``). Clamped to
                ``[0, movieduration - frameduration]``, so a time at or past
                the end selects the last frame.
            exact_frame: If ``True``, decode forward from the keyframe to the
                exact target. If ``False``, return right after the container
                seek, i.e. ``decoded`` is the keyframe at or *before* the
                target. This only applies when a container seek is needed;
                if the target is within ``max_frame_delta`` frames of the
                current position, decoding forward is cheap and is always
                done exactly.
            max_frame_delta: Forward distance, in frames, up to which the
                grabber decodes forward instead of seeking the container.
                Targets behind the current frame always cause a container
                seek.

        Returns:
            ``True`` if ``decoded`` is now the requested frame (or, with
            ``exact_frame=False``, the keyframe before it). ``False`` if the
            target could not be reached: end of stream or decode error before
            the target, or ``SEEK_READAHEAD_LIMIT`` frames decoded without
            reaching it (GOP longer than the limit). ``decoded`` /
            ``frame_info`` then describe the last frame that was decoded.
        """
        self._require_loaded()
        seek_time = max(fractions.Fraction(0),
                        fractions.Fraction(seek_time_sec).limit_denominator(1000000))

        ## a request at/after the last frame's start means "last frame"
        at_end = False
        duration = self.movieduration
        if duration is not None:
            frame_dur = self.frameduration
            last = max(fractions.Fraction(0), duration - frame_dur) if frame_dur else duration
            if seek_time >= last:
                at_end = True
                seek_time = last

        ## target one tick early so frames with pts == target are included
        pts = int(seek_time / self._video.time_base) + self.first_pts - 1

        if self._needs_container_seek(pts, max_frame_delta):
            logger.debug("large seek")
            ## pts is in stream time base since we pass the stream explicitly
            try:
                self._container.seek(max(pts, self.first_pts), backward=True,
                                     any_frame=False, stream=self._video)
            except Exception as e:
                logger.error("seek error in %r: %s", self.name, e)
                self.error = e
                self.eos = True
                if self.raise_on_error:
                    raise
                return False
            self._restart_frames()
            if not self.readframe():
                return False
            if not exact_frame:
                return True

        ahead = 0
        while self.frame_info.pts <= pts and ahead < self.SEEK_READAHEAD_LIMIT and not self.eos:
            if not self.readframe():
                break
            ahead += 1

        if self.frame_info.pts > pts:
            return True                     ## target reached (even on the last allowed read)

        if self.eos:
            if at_end and self.error is None:
                return True                 ## seek-to-end: landed on the last frame
            logger.warning("seek to %.3fs in %r: stream ended before the target frame",
                           float(seek_time), self.name)
        else:
            logger.warning("seek to %.3fs in %r: read-ahead limit (%d frames) reached "
                           "before target frame (GOP too long?)",
                           float(seek_time), self.name, self.SEEK_READAHEAD_LIMIT)
        return False

####
####

import numpy as np
from collections import deque
class AudioFrameGrabberAV(object):
    """Audio track reader with the FrameGrabberAV contract.

    Opens its own container (independent of any video grabber), so
    seeking/decoding audio never disturbs a parallel video decode
    iterator on the same file.

    Public state (after load): ``sample_rate``, ``channels``, ``decoded``
    (the current resampled av.AudioFrame), ``samples`` (its ndarray view),
    ``frame_info`` (pts/time_base/duration of the current audio frame),
    ``first_pts``, ``eos``, ``error``, ``movieposition``.

    Timeline: ``movieposition`` is in seconds relative to ``origin`` --
    by default the first audio packet's pts. To share the video
    timeline, call :meth:`sync_origin` with the video grabber after both
    are loaded; then 0 is the first video frame on both.
    """
    RATE = 48000

    def __init__(self, fmt='s16', layout='stereo', rate=RATE):
        self.fmt, self.layout, self.rate = fmt, layout, rate
        self._reset_state()

    def _reset_state(self):
        """Reset all per-file state to its pre-load value."""
        self.container = None
        self.stream = None
        self.resampler = None
        self.origin = 0
        self.first_pts = -1
        self.decoded = None
        self.samples = None
        self.frame_info = FrameInfo(pts=-1, time_base=fractions.Fraction(0, 1),
                                    duration=-1, key=0)
        self.eos = True
        self.error = None
        self._outq = deque()

    def load(self, source):
        """Open the audio track of ``source`` and decode its first frame.

        Any previously loaded file is closed first. ``source`` is a path
        or any object with a ``name`` attribute (e.g. a video grabber).

        Raises:
            ValueError: if the file has no audio stream. The container is
                closed before raising.
        """
        self.close()
        filename = source.name if hasattr(source, 'name') else source
        try:
            self.container = av.open(filename)
            if not self.container.streams.audio:
                raise ValueError(f"no audio stream in {filename!r}")
            self.stream = self.container.streams.audio[0]
            self.resampler = av.AudioResampler(format=self.fmt,
                                               layout=self.layout, rate=self.rate)
            self.eos = False
            self.readframe()                       ## first_pts becomes real
            self.first_pts = self.frame_info.pts
        except Exception:
            self.close()
            raise

    def sync_origin(self, video_grabber):
        """Anchor movieposition to the video grabber's timeline (0 == first
        video frame). Call after video_grabber.load()."""
        self.origin = video_grabber.first_pts * video_grabber.frame_info.time_base \
                      / self.stream.time_base        ## seconds -> audio pts

    @property
    def movieposition(self):
        if self.frame_info.pts < 0:
            return None
        return (self.frame_info.pts - self.origin) * self.stream.time_base

    def readframe(self):
        """Decode one resampled audio frame into ``decoded``/``samples``.
        Returns True/False at end of stream. Never seeks.

        The class's public timeline is the STREAM timebase (stream.time_base);
        the resampler reports its output frames in its own clock (1/rate,
        verified: out.pts=3216 ticks = 67ms at 48000), so pts is normalized
        at the door and never trusted raw."""
        if self.eos:
            return False
        if self._outq:
            out = self._outq.popleft()                  ## backlog from a previous input frame
        else:
            out = None
            for frame in self.container.decode(audio=0):
                outs = self.resampler.resample(frame)
                outs = outs if isinstance(outs, (list, tuple)) else [outs]
                if not outs:
                    continue        ## resampler buffering: emit nothing for this input; keep going
                out = outs[0]
                self._outq.extend(outs[1:])
                break
            if out is None:         ## decode iterator exhausted without emitting anything
                self.eos = True
                return False
        ## normalize pts from the resampler's clock into the stream's:
        ## 3216 ticks * (1/48000) / (1/1000) = 67 (ms) -- the same timeline
        ## the container seek uses and movieposition reports in
        out_tb = out.time_base or fractions.Fraction(1, self.rate)
        pts = int(fractions.Fraction(out.pts) * out_tb / self.stream.time_base) \
              if out.pts is not None else -1
        arr = out.to_ndarray()
        if arr.shape[0] == 1:       ## packed s16: (1, samples*channels) -> (samples, channels)
            arr = arr.reshape(-1, len(out.layout.channels))
        self.decoded = out
        self.samples = arr          ## (n_samples, n_channels) interleaved
        self.frame_info = FrameInfo(pts=pts,
                                    time_base=self.stream.time_base,
                                    duration=out.samples, key=0)
        return True

    def read_until(self, t_sec):
        """Decode frames until ``movieposition >= t_sec``; returns the
        samples covering [previous position, t_sec) as an ndarray
        (n_samples, n_channels), or None if no frames were covered."""
        chunks = []
        while not self.eos and (self.movieposition is None
                                or self.movieposition < t_sec):
            if not self.readframe():
                break
            chunks.append(self.samples)                               ## <-- the missing line
        result = np.concatenate(chunks, axis=0) if chunks else None
        return result

    def seek(self, seek_time_sec=0.0):
        """Seek to the first audio frame at or after ``seek_time_sec``.

        Audio packets are all independently decodable (no keyframes), so
        a container seek plus decoding forward one packet is exact.
        Returns True if a frame was decoded."""
        if self.frame_info.pts >= 0 and abs(seek_time_sec - float(self.movieposition)) < 0.02:
            return True                                 ## already there: no-op
        self.eos = False
        target = fractions.Fraction(seek_time_sec)
        self.container.seek(int(target / self.stream.time_base + self.origin),
                            stream=self.stream)
        if self.readframe() and self.movieposition > target:
            return True                                 ## exact (audible gap <= 1 packet)
        return self.readframe()

    def close(self):
        """Safe to call more than once."""
        if self.container is not None:
            self.container.close()
        self._reset_state()

    def __enter__(self): return self
    def __exit__(self, *a): self.close(); return False
