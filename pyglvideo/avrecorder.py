"""Video encoder based on PyAV."""

import av
import numpy as np
import fractions

ffps={
    '23.98' : fractions.Fraction(24000,1001),#120000,5005
    '24.00' : fractions.Fraction(90000,3750),
    '25.00' : fractions.Fraction(90000,3600),
    '29.97' : fractions.Fraction(30000,1001),
    '30.00' : fractions.Fraction(90000,3000),
    '47.95' : fractions.Fraction(48000,1001),
    '50.00' : fractions.Fraction(90000,1800),
    '59.94' : fractions.Fraction(60000,1001),
    '60.00' : fractions.Fraction(60000,1000),
    '119.88': fractions.Fraction(120000,1001),
    '120.00': fractions.Fraction(6000,500)
    }


def _parse_fps(fps):
    if isinstance(fps, fractions.Fraction):          ## <- replace with fractions.Fraction per #1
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
    if isinstance(fps, (float, int)):
        key = f"{fps:.2f}"
        if key in ffps:
            return ffps[key]
        raise ValueError(f"fps {fps!r} does not match any known standard rate")
    raise ValueError(f"Cannot interpret fps {fps!r} (got {type(fps).__name__})")

_BITRATE_SUFFIXES = {'k': 1000, 'K': 1000,
                     'm': 1_000_000, 'M': 1_000_000,
                     'g': 1_000_000_000, 'G': 1_000_000_000}

def _parse_bitrate(value):
    """Parse a bitrate into bits/s (int).

    Accepts an int (bits/s, passthrough), or a string number with an
    optional k/K, m/M or g/G suffix, e.g. '8000K', '10M', '1G'.
    Suffixes follow ffmpeg's decimal (SI) convention: 1M = 1,000,000.

    Raises:
        ValueError: on unparseable strings, unknown suffixes, or
            non-positive values.
        TypeError: on unsupported input types.
    """
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        if v[-1] in _BITRATE_SUFFIXES:
            multiplier = _BITRATE_SUFFIXES[v[-1]]
            v = v[:-1]
        else:
            multiplier = 1
        try:
            base = float(v)
        except ValueError:
            raise ValueError(
                f"cannot parse bitrate {value!r}: expected e.g. '8000K', '10M', '1.5G' or a plain number") from None
        value = base * multiplier
    elif isinstance(value, (int, float)):
        value = float(value)
    else:
        raise TypeError(f"bitrate must be a str or number, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"bitrate must be positive, got {value}")
    return int(round(value))

class FrameRecorderAV:
    """Video encoder based on PyAV.

    Typical use::

        with FrameRecorderAV('out.mp4', 1920, 1080,
                              options={'pixel_format': 'nv12'}) as rec:
            rec.putframe((y, uv))

    Args:
        output_path: path of the video file to write.
        width, height: frame size in pixels.
        codec: encoder name, e.g. 'h264', 'hevc', 'libx264', 'ffv1'.
            Must name an encoder available in this PyAV build.
        fps: frame rate. Accepted forms: a table key ('29.97', '50.00',
            ... see fps2frac), a 'num:den' ratio string ('30000:1001'),
            a float/int matching a table key by 2-decimal rounding, or
            a fractions.Fraction.
        options: encoder options, forwarded to the codec context. The
            defaults {'preset': 'slow', 'crf': '22'} are merged with the
            ones given (caller keys win). Recognized special keys:
            'pixel_format': 'yuv420p' (default, for 1-plane rgb input)
                or 'nv12' (for 2-plane (y,uv) input).
            'bitrate': average bitrate in bits/s, e.g. '10M' (SI: 1M =
                1,000,000). If set, takes precedence over crf (the
                two rate-control modes are mutually exclusive).
            Any other key is passed through to the encoder as-is.

    Timestamps: frames are stamped sequentially at ``fps`` (constant
    frame rate); ``putframe`` accepts no explicit pts.

    Raises:
        ValueError: on an unsupported fps form or plane layout.
        TypeError: on unsupported argument types.
        av.codec.UnknownCodecError: if ``codec`` is not an available encoder.
    """
    def __init__(self,output_path,width,height,
                 codec='h264',
                 fps='29.97',
                 options={'preset':'slow',
                          'crf':'22'}
                ):
        """
        Video encoder based on PyAV (see the class docstring for details).

        Args:
            output_path: Encoded video file path.
            width: Output video width.
            height: Output video height.
            codec: Encoding codec identifier: 'h264', 'hevc', 'libx264',
                'ffv1', ...
            fps: Output video fps.
            options: Options passed to the encoder; may include any option
                understandable by ffmpeg. Recognized special keys are
                'pixel_format' ('yuv420p' by default for 1-plane rgb input,
                'nv12' for 2-plane (y, uv) input) and 'bitrate' (average
                bitrate in bits/s, e.g. '10M' = 10,000,000). The defaults
                {'preset': 'slow', 'crf': '22'} are merged with the ones
                given (caller keys win).
        """
        ## never mutate the caller's dict: work on our own copy
        _options = dict(options) if options else {'preset': 'slow', 'crf': '22'}
        self._codec = av.Codec(codec, 'w')
        self.width=width
        self.height=height
        self.output_path=output_path
        self.codec=codec ## av.Codec(codec,)
        self.backend='av'
        self._pxformat = _options.pop("pixel_format", "yuv420p")
        _bitrate = _parse_bitrate(_options.pop("bitrate", None))
        if _bitrate is not None:
            _options.pop("crf", None)          ## mutually exclusive rate control (#4)
        self._fps=_parse_fps(fps)
        self._frame_count = -1
        self._closed = False

        self._container = av.open(output_path, mode="w")
        self._stream = self._container.add_stream(codec, rate=self._fps,options=_options)
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt=self._pxformat

    @property
    def frames_per_sec(self):
        """Frame rate of the recording as ``fractions.Fraction``."""
        return self._fps

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def putframe(self,data,*args,**kwargs):
        """Encode and mux one frame.

        Accepts:
          - ``(rgb,)``: a single packed rgb plane (numpy array or anything
            np.asarray accepts). Requires pixel_format 'yuv420p' (default).
          - ``(y, uv)``: two dlpack-compatible planes. Requires
            pixel_format 'nv12'.

        Raises:
            ValueError: if ``data`` is not a 1- or 2-plane tuple, or the
                planes do not match the configured pixel format.
            RuntimeError: if the recorder is closed.

        Valid combinations:
        - cpu  RGB frames + pixel_format='yuv420p'
        - cpu  Y+UV frames + pixel_format='nv12'
        - cuda Y+UV frames + pixel_format='nv12'
        - cpu Y+U+V frames (not implemented, but should be doable)
        """
        if self._closed:
            raise RuntimeError(f"{self.__class__.__name__} is closed; create a new recorder")
        if not isinstance(data, tuple):
            raise ValueError(f"{self.__class__.__name__}.putframe expects a tuple of planes, got {type(data).__name__}")
        if not 1 <= len(data) <= 2:
            raise ValueError(
                f"{self.__class__.__name__}.putframe expects 1 or 2 planes, got {len(data)}")
        elif len(data)==2:
            if self._stream.pix_fmt!='nv12':
                raise ValueError(f"2-plane (y,uv) frames require pixel_format 'nv12', got {self._stream.pix_fmt!r}")
            if not (hasattr(data[0], '__dlpack__') and hasattr(data[1], '__dlpack__')):
                raise ValueError("2-plane frames require dlpack-compatible (y, uv) planes")
            frame=av.VideoFrame.from_dlpack(data,format='nv12')
            #from PIL import Image ## debug
            #y=data[0][::2,::2]
            #u=data[1][:,::2]
            #v=data[1][:,1::2]
            #Image.merge('YCbCr', (Image.fromarray(np.uint8(y)), 
            #                      Image.fromarray(np.uint8(u)),
            #                      Image.fromarray(np.uint8(v)))).show()
        elif (len(data)==1) and (isinstance(data[0],np.ndarray) \
                                or hasattr(data[0],'__buffer__')\
                                or hasattr(data[0],'__array_interface__')):
            if self._stream.pix_fmt!='yuv420p':
                raise ValueError(f"1-plane rgb frames require pixel_format 'yuv420p', got {self._stream.pix_fmt!r}")
            #frame=av.VideoFrame.from_ndarray(np.frombuffer(data[0],dtype=np.ubyte).reshape(self.height,self.width,3)) ## av 17.0.0 auto converts
            frame=av.VideoFrame.from_ndarray(np.asarray(data[0]).reshape(self.height, self.width, 3))
        else:
            raise ValueError(f"{self.__class__.__name__} only accepts tuples matching the following scheme\n"+
                             "(rgb,), pixel_format=='yuv420p' with rgb being np.array or any oject implementing __array_interface__ or __buffer__\n"+
                             "(y,uv), pixel_format=='nv12' with y,uv being any oject implementing __dlpack__ protocol\n"
                             )
        ## mux the frame
        self._frame_count += 1
        frame.pts = self._frame_count
        frame.time_base = 1 / self._fps
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def close(self):
        """Flush the encoder and close the container."""
        if self._closed:
            return
        self._closed = True
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()