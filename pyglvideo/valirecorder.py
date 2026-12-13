"""NVENC video encoder built on VALI, muxed with PyAV."""

import logging
import python_vali as vali
import numpy as np
import av
import fractions

logger = logging.getLogger(__name__)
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

def fps2frac(fps):
    if isinstance(fps, str) and fps in ffps.keys():
        return ffps[fps]
    elif isinstance(fps, str) and ":" in fps:
        num=int(fps.split(':')[0])
        den=int(fps.split(':')[1])
        return fractions.Fraction(num,den)
    elif (isinstance(fps, float) or isinstance(fps, int)) and f"{fps:.2f}" in ffps.keys():
        return ffps[f"{fps:.2f}"]
    elif isinstance(fps, fractions.Fraction):
        return fps

class ColorConverterVALI:
    def __init__(self, width: int, height: int, device: int,
                 color_space=vali.ColorSpace.BT_709,
                 color_range=vali.ColorRange.MPEG):
        """Colorspace conversion chain.

        Args:
            width: Video frame width.
            height: Video frame height.
            device: GPU device identifier.
            color_space: Colorspace for the conversion steps. NOTE: VALI's
                RGB->YUV420 kernels only accept BT_601/MPEG (BT_709 raises
                UNSUPPORTED_FMT_CONV_PARAMS) — verified empirically; keep
                BT_601 here.
            color_range: Color range for the conversion steps (MPEG =
                limited).
        """
        self.width = width
        self.height = height
        self.gpu_id = device
        self.cc_ctx = vali.ColorspaceConversionContext(color_space, color_range)
        self.chain = []
        self.surfaces = []
        self.color_space = color_space
        self.color_range = color_range

    def add(self, in_format: vali.PixelFormat, out_format: vali.PixelFormat) -> None:
        """Adds a conversion step to the chain."""
        self.surfaces.append(vali.Surface.Make(out_format, self.width,
                                               self.height, self.gpu_id))
        self.chain.append(vali.PySurfaceConverter(self.gpu_id))

    def run(self, surface: vali.Surface) -> vali.Surface:
        """Run the conversion chain on ``surface``.

        Raises RuntimeError if any step fails, so a broken conversion can
        never feed stale surface contents to the encoder.
        """
        src = surface
        for step, (cvt, dst) in enumerate(zip(self.chain, self.surfaces)):
            success, info = cvt.Run(src, dst, self.cc_ctx)
            if not success:
                raise RuntimeError(
                    f"color conversion step {step} "
                    f"({src.Format.name} -> {dst.Format.name}) failed: {info}")
            src = dst
        return self.surfaces[-1].Clone()


class FrameRecorderVALI:
    """Video encoder based on VALI (NVIDIA NVENC), muxed with PyAV.

    Typical use::

        with FrameRecorderVALI('out.mkv', 1920, 1080,
                               codec='hevc', options={'profile': 'main10'}) as rec:
            rec.putframe((rgb,))

    Frames must be RGB; conversion to the encoder's NV12 input happens on
    the GPU (VALI RGB->YUV420 kernels only accept BT_601/MPEG — see
    ColorConverterVALI). Encoded packets are muxed into the output
    container by PyAV, so output_path selects the container format by
    extension as usual.

    Args:
        output_path: path of the video file to write (container format
            chosen by extension, e.g. .mkv, .mp4, .ts).
        width, height: frame size in pixels. Must not exceed the codec's
            NVENC limit (h264: 4096, hevc: 8192, av1: 8192) and must be
            even; the constructor raises ValueError otherwise.
        codec: NVENC codec name: 'h264' | 'hevc' | 'av1' (av1 encoding
            requires RTX 40+; the constructor validates the combination
            on a throwaway encoder session and raises otherwise).
        fps: frame rate. Accepted forms: a table key ('29.97', '50.00',
            ...), a 'num:den' ratio string ('30000:1001'), a float/int
            matching a table key by 2-decimal rounding, or a
            fractions.Fraction.
        options: encoder options, merged over the defaults
        {'preset': 'P4', 'tuning_info': 'high_quality',
         'profile': 'main'} (caller keys win). Recognized keys include
        'preset' (P1..P7), 'tuning_info', 'profile' (per-codec: hevc ->
        main/main10/rext, h264 -> main/high), 'bitrate', 'gop'. The keys
        'codec', 'fps' and 's' are managed by the constructor and must
        not be passed.

    Timestamps: frames are stamped sequentially at ``fps`` (constant
    frame rate); ``putframe`` accepts no explicit pts. dts == pts is
    valid because the default preset emits no B-frames (verified: I/P
    census only); changing to a B-frame preset requires timestamp work.

    Divergences from FrameRecorderAV: NVENC hardware encoding only (no
    software fallback); RGB input only; ``device`` selects the GPU;
    ``is_hw_owned``/``tgt_format``-style options do not exist here.

    Raises:
        ValueError: on unsupported codec or oversize/odd dimensions,
            invalid fps, or an encoder option combination the GPU
            rejects (validated at construction).
    """
    DEFAULT_OPTIONS = {'preset': 'P4',
                       'tuning_info': 'high_quality',
                       'profile': 'main'}
    def __init__(self, output_path, width, height,*,
                 codec='hevc',
                 fps= '29.97',
                 options=None,
                 device=0):
        """
        NVENC video encoder via VALI, muxed with PyAV.

        VALI does not implement a muxing step; encoded packets are muxed
        into the output container by PyAV. See the class docstring for the
        full argument reference.

        Args:
            output_path: Encoded video file path.
            width: Output video width.
            height: Output video height.
            codec: Encoding codec identifier: 'h264' | 'hevc' | 'av1'.
            fps: Output video fps.
            options: Options passed to the encoder, merged over the defaults
                {'preset': 'P4', 'tuning_info': 'high_quality',
                'profile': 'main'}. Recognized keys include 'preset'
                (P1..P7), 'tuning_info' ('high_quality' |
                'ultra_low_latency'), 'profile' (see class docstring),
                'bitrate' (average bitrate, e.g. '10M' or '1K'), 'gop'
                (interval between I-frames), 'multipass' ('0' | '1') and
                'lookahead' (how far to look ahead; more is slower but
                better quality). The keys 'codec', 'fps' and 's' are
                managed by the constructor.
            device: What GPU device to use. Defaults to the default GPU (0).
        """
        self.codec = codec
        self.device = device
        self.output_path=output_path
        max_dim = {'h264': 4096, 'hevc': 8192, 'av1': 8192}.get(codec)
        if max_dim is None:
            raise ValueError(
                f"{self.__class__.__name__}: unsupported codec {codec!r}; use 'h264' or 'hevc'")
        if width > max_dim or height > max_dim:
            raise ValueError(
                f"{self.__class__.__name__}: frame {width}x{height} exceeds the {codec} limit of {max_dim}x{max_dim}; encode with 'hevc' instead")
        self.width = width
        self.height = height
        if  self.width % 2 or self.height % 2: 
            raise ValueError(f"... even dimensions required, got {self.width}x{self.height}")
        self._fps=fps2frac(fps)
        self._fps_num=self._fps.numerator
        self._fps_den=self._fps.denominator
        ## vali expects a string for fps...
        fps_str=f"{float(self._fps):.2f}"

        self.backend='vali'
        # Create encoding parameters dictionnary that will be passed to the Nvidia encoder
        enc_params = dict(self.DEFAULT_OPTIONS)
        if options:
            enc_params.update(options)
        enc_params.update({'codec': codec,
                           'fps': fps_str,
                           's': f"{self.width}x{self.height}"})
        ## VALI defers NVENC initialization to the first encode: validate the
        ## codec/preset/tuning/profile combination NOW, on a THROWAWAY
        ## encoder instance. The first packet of an encoder session carries
        ## SPS/PPS/IDR — encoding with the real instance here would consume
        ## it and the recording would start mid-stream (unplayable).
        try:
            probe_enc = vali.PyNvEncoder(enc_params, self.device)
            probe_surface = vali.Surface.Make(vali.PixelFormat.NV12,self.width, self.height, self.device)
            probe_buf = np.ndarray(shape=(0), dtype=np.uint8)
            probe_enc.EncodeSingleSurface(probe_surface, probe_buf, sync=True)
        except Exception as e:
            raise ValueError(
                f"cannot initialize {codec} encoder on device {self.device} "
                f"({self.width}x{self.height}) with options {enc_params}: {e}. "
                f"Check that preset is one of P1..P7, the profile matches the "
                f"codec (hevc: main/main10/rext; h264: main/high), and the GPU "
                f"supports this codec (av1 encoding requires RTX 40+)") from None

        ## the REAL encoder is created after validation, its session pristine
        self.nv_enc = vali.PyNvEncoder(enc_params, self.device)
        self.enc_frame = np.ndarray(shape=(0), dtype=np.uint8)  # Encoding buffer

        # Create color converter that converts to the suitable export color space (NV12)
        to_nv12 = ColorConverterVALI(self.width, self.height, self.device,
                                     color_space=vali.ColorSpace.BT_601,
                                     color_range=vali.ColorRange.MPEG)
        to_nv12.add(vali.PixelFormat.RGB, vali.PixelFormat.YUV420)
        to_nv12.add(vali.PixelFormat.YUV420, vali.PixelFormat.NV12)
        self.to_nv12 = to_nv12
        
        ## create uploader and color converters
        self.to_gpu=vali.PyFrameUploader(self.device)

        ## create av muxer
        self._dstfile = av.open(self.output_path, 'w')
        self.out_stream = self._dstfile.add_stream(codec,rate=self._fps)
        self.out_stream.width = self.width
        self.out_stream.height = self.height
        self.framecnt=0
        self._closed = False
        
        self.rgb_surface=vali.Surface.Make(vali.PixelFormat.RGB,self.width,self.height, self.device)
        self.to_gpu.Run(np.array([0]*self.width*self.height*3,dtype=np.uint8),self.rgb_surface)

        logger.info("FrameRecorderVALI: %s %dx%d @ %s (%s/%s fps) -> %r",
                    codec, self.width, self.height, self._fps,
                    self._fps_num, self._fps_den, self.output_path)

    @property
    def frames_per_sec(self):
        """Frame rate of the recording as ``fractions.Fraction``."""
        return self._fps
    
    def putframe(self,data,cpy="gpu"):
        """Encode and mux one frame.

        Accepts ``(rgb,)``: a single packed rgb plane, either a CPU numpy
        array (uploaded to the GPU) or a CUDA tensor exposing the dlpack
        protocol (wrapped as a VALI surface, no copy). The plane must
        match the recorder's width*height*3 bytes.

        Raises:
            ValueError: if ``data`` is not a 1-element tuple of planes, or
                the plane matches none of the supported forms.
            RuntimeError: if the recorder is closed, or upload/conversion/
                encoding fails.
        """
        if self._closed:
            raise RuntimeError(
                f"{self.__class__.__name__} is closed; create a new recorder")
        if not isinstance(data, tuple):
            raise ValueError(
                f"{self.__class__.__name__}.putframe expects a tuple of planes, "
                f"got {type(data).__name__}")
        if len(data) != 1:
            raise ValueError(
                f"{self.__class__.__name__}.putframe expects exactly 1 plane "
                f"(packed rgb); got {len(data)} planes")
        if isinstance(data[0],np.ndarray) \
            or hasattr(data[0],'__buffer__')\
            or hasattr(data[0],'__array_interface__'):
            self.to_gpu.Run(np.array(np.frombuffer(data[0],dtype=np.uint8)),self.rgb_surface)
        elif(hasattr(data[0],'__dlpack__')) and data[0].__dlpack_device__()[0]==2:
            self.rgb_surface=vali.Surface.from_dlpack(data[0].__dlpack__(),format=vali.PixelFormat.RGB)
        else:
            raise ValueError(f"tuple elements for {self.__class__.__name__}.putframe must be np.arrays, or implement one of __dlpack__(), __array_interface__(), __buffer__(),")

        rawnv12=self.to_nv12.run(self.rgb_surface)
        success = self.nv_enc.EncodeSingleSurface(rawnv12, self.enc_frame, sync = True)
        if success:
            self._mux(self.enc_frame)

    def _mux(self, packet_bytes):
        """Mux one encoded packet into the output container.

        Packets are timestamped sequentially at the configured fps
        (constant frame rate); NVENC emits them in presentation order for
        B-free presets, so dts == pts is valid.
        """
        pkt = av.packet.Packet(packet_bytes)
        pkt.pts = self.framecnt * self._fps_den
        pkt.dts = pkt.pts
        pkt.time_base = fractions.Fraction(1, self._fps_num)
        pkt.stream = self.out_stream
        self._dstfile.mux(pkt)
        self.framecnt += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        """Flush the encoder and close the output container.

        Safe to call more than once; called automatically by the context
        manager. putframe() after close() raises RuntimeError.
        """
        if self._closed:
            return
        self._closed = True
        try:
            flushed = 0
            while True:
                success = self.nv_enc.FlushSinglePacket(self.enc_frame)
                if not success:
                    break
                self._mux(self.enc_frame)
                flushed += 1
        finally:
            self._dstfile.close()
            logger.info("FrameRecorderVALI: closed %r after %d frames "
                        "(%d flushed on close)", self.output_path,
                        self.framecnt, flushed)

    