"""Frame-accurate video frame grabber built on the NVIDIA VALI decoder."""

import logging
import python_vali as vali      # using VALI
import numpy as np
import fractions

from .common import FrameInfo

logger = logging.getLogger(__name__)

vali_pixel_formats={
 'y': vali.PixelFormat.Y,
 'rgb': vali.PixelFormat.RGB,
 'nv12': vali.PixelFormat.NV12,
 'yuv420': vali.PixelFormat.YUV420,
 'yuv420p': vali.PixelFormat.YUV420,
 'rgb_planar': vali.PixelFormat.RGB_PLANAR,
 'bgr': vali.PixelFormat.BGR,
 'yuv444': vali.PixelFormat.YUV444,
 'yuv444_10bit': vali.PixelFormat.YUV444_10bit,
 'yuv420_10bit': vali.PixelFormat.YUV420_10bit,
 'undefined': vali.PixelFormat.UNDEFINED,
 'rgb_32f': vali.PixelFormat.RGB_32F,
 'rgb_32f_planar': vali.PixelFormat.RGB_32F_PLANAR,
 'yuv422': vali.PixelFormat.YUV422,
 'p10': vali.PixelFormat.P10,
 'p12': vali.PixelFormat.P12
}

supported_pixel_formats=['nv12','rgb','yuv420','yuv444']
class OnePassConverter:
    def __init__(self,fmt,w,h,device):
        #self.fmt, self.w, self.h=fmt, w, h
        self.cvt=vali.PySurfaceConverter(gpu_id=device)
        
    def Run(self,src,dst,cc_ctx):
        success,details=self.cvt.Run(src,dst,cc_ctx)
        return success, details

class FrameGrabberVALI(object):
    """Sequential and random-access video frame reader (NVIDIA VALI backend).

    Frame-accurate seeking works like FrameGrabberAV: the container is
    seeked to a point at or before the target and frames are decoded
    forward until the exact frame is reached (up to SEEK_READAHEAD_LIMIT
    frames, GOP-bound). Positions are expressed in seconds relative to
    the first decoded frame (``first_pts``), so ``0`` is always the first
    frame of the video stream.

    Public state (valid after a successful :meth:`load`):

    * ``width`` / ``height``: frame size in pixels.
    * ``frames_per_sec``: ``fractions.Fraction`` or ``None`` if unknown.
    * ``frame_info``: :class:`FrameInfo` of the current frame (``decoded``).
    * ``first_pts``: pts, in packet timebase ticks, of the first video frame.
    * ``decoded``: the current VALI Surface (after ``tgt_format``
      conversion), or ``None`` if no frame has been decoded. With
      ``is_hw_owned=False``, ``planes`` returns downloaded numpy buffers
      instead.
    * ``eos``: ``True`` once the end of the stream was reached or decoding
      failed. It is reset by every container seek.
    * ``error``: the failure details that stopped decoding, or ``None``.
    * ``px_format``: pixel format name of the current (converted) surface.

    Divergences from FrameGrabberAV:

    * ``hwaccel`` must request hardware decoding (``True``/``'cuda'``/
      ``'nvdec'``); there is no software fallback (use FrameGrabberAV for
      that). ``ValueError`` otherwise.
    * ``is_hw_owned`` defaults to ``True`` (frames stay on the GPU as VALI
      surfaces); FrameGrabberAV defaults to ``False``.
    * ``tgt_format`` defaults to ``'nv12'``; with ``is_hw_owned=False`` only
      ``'nv12'``, ``'rgb'``, ``'yuv420'`` and ``'yuv444'`` are supported.
    * ``error`` holds VALI's failure info, not an ``FFmpegError``.

    Args:
        hwaccel: ``True``/``'cuda'``/``'nvdec'`` (default ``'cuda'``).
        tgt_format: pixel format to convert decoded surfaces to.
        is_hw_owned: keep frames in GPU memory (True, default) or download
            them to CPU buffers (False).
        raise_on_error: if ``True``, decode errors are re-raised from
            :meth:`readframe` / :meth:`seek`. If ``False`` (default) they
            are logged, stored in ``error`` and treated as end of stream.

    Raises:
        TypeError: on unrecognized keyword arguments.
        ValueError: if ``hwaccel`` requests software decoding, or
            ``is_hw_owned=False`` with an unsupported ``tgt_format``.
    """
    SEEK_READAHEAD_LIMIT = 1000
    def __init__(self,hwaccel='cuda', tgt_format='nv12', is_hw_owned=True,
                 raise_on_error=False,device=0):
        if hwaccel not in (True, 'cuda', 'nvdec'):
            raise ValueError(f"VALI backend requires hwaccel=True/'cuda'/'nvdec', got {hwaccel!r}")
        self.raise_on_error = bool(raise_on_error)
        self.hwaccel = 'cuda'
        self.is_hw_owned=is_hw_owned ## by default, we keep data on gpu
        self.tgt_format=tgt_format
        if not self.is_hw_owned and self.tgt_format not in supported_pixel_formats:
            raise ValueError(f"Conversion to {self.tgt_format} with is_hw_owned=False is not supported")
        self.backend='vali'
        self.device = device
        self._reset_state()

    def load(self, filename,**kwargs):
        """Open ``filename``, decode its first frame and rewind to it.

        ffmpeg / PyAV use 1µs as their time unit.
        """
        self.close()
        self.name = filename
        try:
            try:
                self._nvDec = vali.PyDecoder(filename, opts={}, gpu_id=self.device)
            except Exception as e:
                raise ValueError(f"cannot open {filename!r}: {e}") from None

            ## frame rate as an exact Fraction (matches FrameGrabberAV.base_rate)
            if self._nvDec.Framerate:
                den_ = round(1/(self._nvDec.Timebase*self._nvDec.Framerate))
                num_ = round(self._nvDec.Framerate*den_)
                self._frames_per_sec = fractions.Fraction(num_, den_)
            else:
                logger.warning("unknown frame rate in %r", filename)
                self._frames_per_sec = None        ## grabber's "unknown" convention
            ## packet timebase must be a clean divisor of 1 second (e.g. 1/90000):
            if self._nvDec.Timebase <= 0 or \
               abs(1/self._nvDec.Timebase - int(1/self._nvDec.Timebase)) > 0.05:
                raise ValueError(f"unexpected decoder timebase {self._nvDec.Timebase}")
            self._num_frames = self._nvDec.NumFrames
            self.width, self.height = self._nvDec.Width, self._nvDec.Height

            tgt_color_space=self._nvDec.ColorSpace if self._nvDec.ColorSpace!=vali.ColorSpace.UNSPEC else vali.ColorSpace.BT_709
            tgt_color_range=self._nvDec.ColorRange if self._nvDec.ColorRange!=vali.ColorRange.UDEF else vali.ColorRange.MPEG
            self._cc_ctx = vali.ColorspaceConversionContext(tgt_color_space,tgt_color_range)
            self._nvCvt=OnePassConverter(self._nvDec.Format,self._nvDec.Width,self._nvDec.Height,self.device)
            ## create downloader and buffer for CUDA ->CPU ->GL pipeline
            self._nvDwn = vali.PySurfaceDownloader(self.device)
            ## reusable per-file buffers: dimensions are fixed once the stream
            ## is open, so allocate the decoded/converted GPU surfaces and the
            ## CPU download scratch once instead of on every frame
            self._surf_gpu = vali.Surface.Make(self._nvDec.Format,
                                               self._nvDec.Width,
                                               self._nvDec.Height, 0)
            self._surf_converted = None
            self._cpu_scratch = None

            self._duration = self._compute_duration()
            self.eos=False
            self._pckt_timebase = int(1/self._nvDec.Timebase)
            if not self.seek(0.0) or self.decoded is None:
                raise ValueError(f"no decodable video frame in {filename!r}")
            self.first_pts = self.frame_info.pts
        except Exception:
            self.close()
            raise

    def _compute_duration(self):
        """Duration in seconds as fractions.Fraction, or None if unknown."""
        if self.frames_per_sec and self._num_frames:
            return fractions.Fraction(self._num_frames, 1) / self.frames_per_sec
        if self._nvDec.Duration and self._nvDec.Duration > 0:
            return fractions.Fraction(self._nvDec.Duration)
        try:
            hh, mm, ss = self._nvDec.Metadata['video_stream']['DURATION'].split(':')
            return int(hh)*3600 + int(mm)*60 + fractions.Fraction(ss.replace(',', '.'))
        except Exception:
            logger.warning("cannot determine duration of %r", self.name)
            return None
        
    @property
    def frames_per_sec(self):
        """Frame rate as ``fractions.Fraction``, or ``None`` if unknown."""
        return self._frames_per_sec

    @property
    def movieduration(self):
        """Duration in seconds as ``fractions.Fraction``, or ``None`` if unknown."""
        self._require_loaded()
        return self._duration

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
        position is unknown."""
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
        if self.is_hw_owned:
            return self.decoded.Planes if self.decoded is not None else ()
        if self._cpu_buffers is not None:
            return tuple(self._cpu_buffers)
        return ()
    
    def position_from_index(self, idx):
        """Time in seconds of frame ``idx`` (``Fraction``), or ``None`` if
        the frame rate is unknown."""
        if not self.frames_per_sec:
            return None
        return idx / self.frames_per_sec

    def _frame_duration_pts(self):
        """Nominal frame duration in packet time-base ticks, or -1 if unknown."""
        if self._pckt_timebase and self.frames_per_sec:
            return round(self._pckt_timebase / self.frames_per_sec)
        return -1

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

        When the target is behind the current frame, or farther ahead than
        ``max_frame_delta`` frames, the container is seeked (via a VALI
        ``SeekContext``) and frames are decoded forward from there to the
        exact target — up to ``SEEK_READAHEAD_LIMIT`` frames (GOP bound).

        Args:
            seek_time_sec: target time in seconds, relative to the first
                frame. Clamped to ``[0, movieduration - frameduration]`` when
                the duration is known, so a time at or past the end selects
                the last frame.
            exact_frame: if ``False``, return immediately after the container
                seek (``decoded`` is the keyframe at or before the target)
                instead of decoding forward to the exact target.
            max_frame_delta: forward distance, in frames, up to which the
                grabber decodes forward instead of seeking the container.

        Returns:
            ``True`` if ``decoded`` is now the requested frame. ``False`` if
            the target could not be reached (end of stream or decode error
            before the target; ``decoded``/``frame_info`` then describe the
            last frame that was decoded).
        """
        self._require_loaded()
        if self.frames_per_sec is None:
            raise RuntimeError("cannot seek: frame rate is unknown")
        seek_time = max(fractions.Fraction(0),
                        fractions.Fraction(seek_time_sec).limit_denominator(1000000))
        at_end = False
        duration = self.movieduration
        if duration is not None:
            last = max(fractions.Fraction(0), duration - self.frameduration)
            seek_time = min(seek_time, last)
            if seek_time >= last:
                at_end = True

        ## target one tick early so a frame with pts == target is included
        pts = int(seek_time * self._pckt_timebase) + self.first_pts - 1

        if self._needs_container_seek(pts, max_frame_delta):
            logger.debug("large seek")
            self.eos = False
            ## clamp at 0: VALI rejects negative seek_ts (FAIL), and the
            ## initial seek(0.0) with first_pts=-1 would otherwise go negative
            seek_ts = max(0.0, float(seek_time) + self.first_pts/self._pckt_timebase
                          - float(self.frameduration))
            seek_ctx = vali.SeekContext(seek_ts=seek_ts)
            pdata = vali.PacketData()
            success, _ = self._decode(pdata, seek_ctx)
            if not success:
                return False
            self.frame_info = FrameInfo(
                pts=pdata.pts,
                time_base=fractions.Fraction(1, self._pckt_timebase),
                duration=self._frame_duration_pts(),
                key=pdata.key)
            if not exact_frame:
                return True

        ahead = 0
        while self.frame_info.pts <= pts \
                and ahead < self.SEEK_READAHEAD_LIMIT and not self.eos:
            if not self.readframe():
                break
            ahead += 1
        if self.frame_info.pts > pts:
            return True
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

    def _decode(self, *args, **kwargs):
        """Decode one surface, convert to ``tgt_format``, download if needed.

        On failure: sets ``self.eos`` and ``self.error``, logs, and — if
        ``raise_on_error`` — re-raises. ``self.decoded`` keeps the last
        valid surface; ``self.frame_info`` is left untouched (the caller
        updates it only on success).
        """
        decoded = self._surf_gpu
        success, info = self._nvDec.DecodeSingleSurface(decoded, *args, **kwargs)
        if (not success) or decoded.IsEmpty:
            if 'END_OF_STREAM' in str(info):
                ## normal end of stream: eos without error, same contract as
                ## FrameGrabberAV (``error`` stays None at EOF)
                self.eos = True
            else:
                self._fail(info, "decoding surface")
            return False, info
        if decoded.Format.name.lower() != self.tgt_format:
            if self._surf_converted is None:
                self._surf_converted = vali.Surface.Make(
                    vali_pixel_formats[self.tgt_format],
                    decoded.Width, decoded.Height, 0)
            success, info = self._nvCvt.Run(decoded, self._surf_converted,
                                            self._cc_ctx)
            if not success:
                self._fail(info, "converting surface")
                return False, info
            decoded = self._surf_converted
        self.decoded = decoded
        self.px_format = self.decoded.Format.name.lower()
        if self.is_hw_owned:
            return True, info

        fmt = self.px_format
        if self._cpu_scratch is None:
            ## per-file CPU download buffer (dimensions fixed after load)
            if fmt == 'nv12':
                self._cpu_scratch = np.zeros((3*self.height//2, self.width), np.uint8)
            elif fmt in ('yuv420', 'yuv420p'):
                self._cpu_scratch = np.zeros(3*self.width*self.height//2, np.uint8)
            elif fmt in ('yuv444', 'yuv444p'):
                self._cpu_scratch = np.zeros(3*self.width*self.height, np.uint8)
            elif fmt == 'rgb':
                self._cpu_scratch = np.zeros(self.width*3*self.height, np.uint8)
            else:
                raise ValueError(f"download to CPU not implemented for format {fmt!r}")
        self._yuv_buffer = self._cpu_scratch
        if fmt == 'nv12':
            success, info = self._nvDwn.Run(self.decoded, self._yuv_buffer)
            if not success:
                self._fail(info, "downloading nv12 surface")
                return False, info
            self._cpu_buffers = [self._yuv_buffer[:self.height],
                                 self._yuv_buffer[self.height:]]
        elif fmt in ('yuv420', 'yuv420p'):
            success, info = self._nvDwn.Run(self.decoded, self._yuv_buffer)
            if not success:
                self._fail(info, "downloading yuv420 surface")
                return False, info
            sz = self.height * self.width
            self._cpu_buffers = [
                self._yuv_buffer[:sz].reshape(self.height, self.width),
                self._yuv_buffer[sz:sz+sz//4].reshape(self.height//2, self.width//2),
                self._yuv_buffer[sz+sz//4:].reshape(self.height//2, self.width//2)]
        elif fmt in ('yuv444', 'yuv444p'):
            success, info = self._nvDwn.Run(self.decoded, self._yuv_buffer)
            if not success:
                self._fail(info, "downloading yuv444 surface")
                return False, info
            sz = self.height * self.width
            self._cpu_buffers = [
                self._yuv_buffer[:sz].reshape(self.height, self.width),
                self._yuv_buffer[sz:2*sz].reshape(self.height, self.width),
                self._yuv_buffer[2*sz:3*sz].reshape(self.height, self.width)]
        elif fmt == 'rgb':
            success, info = self._nvDwn.Run(self.decoded, self._yuv_buffer)
            if not success:
                self._fail(info, "downloading rgb surface")
                return False, info
            self._cpu_buffers = [self._yuv_buffer.reshape(self.height, self.width, 3)]
        return True, info

    def _fail(self, info, what):
        """Common failure handling: mark eos, store error, log, maybe raise."""
        self.eos = True
        self.error = info
        logger.error("failed %s in %r: %s", what, self.name, info)
        if self.raise_on_error:
            raise RuntimeError(f"failed {what}: {info}")

    def readframe(self):
        """Decode the next frame into ``self.decoded``.

        Returns:
            ``True`` if a frame was decoded; ``False`` at end of stream or
            on a decode error (re-raised if ``raise_on_error``). In the
            ``False`` case ``decoded`` and ``frame_info`` still describe the
            last valid frame, or ``None`` / the initial value if no frame
            was ever decoded.
        """
        self._require_loaded()
        if self.eos:
            return False
        pdata = vali.PacketData()
        success, info = self._decode(pkt_data=pdata)
        if not success:
            return False
        self.frame_info = FrameInfo(
            pts=pdata.pts,
            time_base=fractions.Fraction(1, self._pckt_timebase),
            duration=self._frame_duration_pts(),
            key=pdata.key)
        return True

    def _reset_state(self):
        """Reset all per-file state to its pre-load value."""
        self.name = None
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
        self._num_frames = None
        self._pckt_timebase = None
        self._duration = None
        self._nvDec = None
        self._cc_ctx = None
        self._nvCvt = None
        self._nvDwn = None
        self._surf_gpu = None
        self._surf_converted = None
        self._cpu_scratch = None
        self._cpu_buffers = None
        self._yuv_buffer = None

    def close(self):
        """Release the decoder. Safe to call more than once.

        Called automatically by :meth:`load` (when re-loading) and by the
        context manager.
        """
        self._nvDec = None          ## check python_vali docs whether an
                                    ## explicit .Destroy() is required here
        self._reset_state()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _require_loaded(self):
        if self._nvDec is None:
            raise RuntimeError("no file loaded; call load() first")