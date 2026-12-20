import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*g_value_get_string.*")
import logging
logging.getLogger().setLevel(logging.ERROR)

from .common import avopt2valiopt
from .glbridge import GLBridgeRGB,GLBridgeYUV420,GLBridgeNV12,GLBridgeOneshot,CudaBridgeNV12,CudaBridgeRGB,GLBridge

try:
    from .avgrabber import FrameGrabberAV, AudioFrameGrabberAV
    from .avrecorder import FrameRecorderAV
    AV_AVAILABLE=True
except:
    AV_AVAILABLE=False

try:
    from .valigrabber import FrameGrabberVALI
    from .valirecorder import FrameRecorderVALI
    VALI_AVAILABLE=True
except:
    VALI_AVAILABLE=False

try:
    from .pilgrabber import FrameGrabberPIL
    PIL_AVAILABLE=True
except:
    PIL_AVAILABLE=False

def FrameGrabber(*args, **kwargs):
    av_kwargs=['hwaccel','is_hw_owned','tgt_format','device','raise_on_error']
    pil_kwargs=['fps','framecount']
    vali_kwargs=['hwaccel','is_hw_owned','tgt_format','device','raise_on_error']

    backend=kwargs.pop('backend','auto')
    if backend=='auto':
        backend='vali' if VALI_AVAILABLE else ('av' if AV_AVAILABLE else 'pil')
    if backend=='av' and AV_AVAILABLE:
        logging.info("Using AV (ffmpeg) backend")
        localkwargs={k:kwargs[k] for k in av_kwargs if k in kwargs.keys()}
        return FrameGrabberAV(*args, **localkwargs)
    elif backend=='pil' and PIL_AVAILABLE:
        logging.info("Using PILLOW (image) backend")
        localkwargs={k:kwargs[k] for k in pil_kwargs if k in kwargs.keys()}
        return FrameGrabberPIL(*args, **localkwargs)
    elif backend=='vali' and VALI_AVAILABLE:
        logging.info("Using NVIDIA VALI backend")
        localkwargs={k:kwargs[k] for k in vali_kwargs if k in kwargs.keys()}
        return FrameGrabberVALI(*args, **localkwargs)
    raise ValueError(f"backend {backend!r} is not available "
                     f"(av={AV_AVAILABLE}, vali={VALI_AVAILABLE}, pil={PIL_AVAILABLE})")

def VideoFrameGrabber(*args, **kwargs):
    return FrameGrabber(*args, **kwargs)

def AudioFrameGrabber(*args, **kwargs):
    return AudioFrameGrabberAV(*args, **kwargs)

def FrameRecorder(*args, **kwargs):
    av_kwargs=['codec','fps','options','device']
    pil_kwargs=['fps','framecount']
    vali_kwargs=['codec','fps','options','device']

    backend=kwargs.pop('backend','auto')
    if backend=='auto':
        backend='av' if AV_AVAILABLE else 'vali'
    if backend=='av' and AV_AVAILABLE:
        logging.info("Using AV (ffmpeg) backend")
        localkwargs={k:v for k,v in kwargs.items() if k in av_kwargs}
        return FrameRecorderAV(*args, **localkwargs)
    elif backend=='vali' and VALI_AVAILABLE:
        logging.info("Using NVIDIA VALI backend")
        localkwargs={k:v for k,v in kwargs.items() if k in vali_kwargs}
        return FrameRecorderVALI(*args, **localkwargs)
    raise ValueError(f"backend {backend!r} is not available "
                     f"(av={AV_AVAILABLE}, vali={VALI_AVAILABLE})")
