"""Shared low-level helpers for the GL bridges (stable and experimental).

Holds everything that does not depend on the per-format bridge classes:
the CUDA wrapper selection (GPUArray / CUDAMappedPBOPtr / cuda_memcpy_2d /
CUDA_API, driven by PYGLVIDEO_CUDA_API), the dlpack -> GL unpack inspector
(__gl_unpack__), dlpack -> PBO transfer (dlpack_to_pbo) and shader compile
checks. Both pyglvideo.glbridge and pyglvideo.experimental.glbridge import
from here, so `from pyglvideo.glbridge import GPUArray` keeps working and
PYGLVIDEO_CUDA_API behaves identically for both implementations.
"""
from OpenGL.GL import *
from ctypes import c_void_p,c_byte,POINTER,cast
import ctypes
from collections import namedtuple
import numpy as np
import itertools
import dlpack
import os
## PYGLVIDEO_CUDA_API=PYCUDA|CUDAPYTHON forces a wrapper; default prefers pycuda
_forced_cuda_api = os.environ.get('PYGLVIDEO_CUDA_API', '').upper() or None
GPUArray = CUDAMappedPBOPtr = cuda_memcpy_2d = None
CUDA_API = None
if _forced_cuda_api in (None, 'PYCUDA'):
    try:
        from pycuda.gpuarray import GPUArray ## requires pytools
        from .cuda_wrap_pycuda_utils import CUDAMappedPBOPtr,cuda_memcpy_2d
        CUDA_API='PYCUDA'
    except:
        if _forced_cuda_api == 'PYCUDA':
            raise
if CUDA_API is None and _forced_cuda_api in (None, 'CUDAPYTHON'):
    try:
        from .cuda_wrap_cudapython_utils import GPUArray,CUDAMappedPBOPtr,cuda_memcpy_2d
        CUDA_API='CUDAPYTHON'
    except:
        if _forced_cuda_api == 'CUDAPYTHON':
            raise

ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

gl_unpack_info=namedtuple('gl_unpack_info',['height',
                                            'width',
                                            'stride',
                                            'components',
                                            'width_in_bytes',
                                            'size_in_bytes',
                                            'ptr',
                                            'device_id',
                                            'device_type',
                                            'typestr'])
def __gl_unpack__(plane):
    try:
        info=dlpack.todict(plane.__dlpack__())['dl_tensor']
    except Exception:
        ## pydlpack's todict rejects DLPackObject (asdlpack output) - check the
        ## device before falling back to the ctypes/cpu path
        try:
            dev_type,dev_id=plane.__dlpack_device__()
            if 'CUDA' in str(dev_type):
                raise RuntimeError('__gl_unpack__: CUDA plane cannot use the cpu fallback')
        except AttributeError:
            pass
        ## when av exports planar format, it outputs an unidimensionnal buffer
        ## unfortunately, reshaping copies the buffer!
        ## pycapsule=np.array(plane).reshape(plane.height,plane.width).__dlpack__()
        ## but we can re-create the np.array using ctypes
        ## the code assumes that plane.__dlpack__() never fails when data is on gpu!
        ## because stride may be present, we cannot directly use ctypeslib.asarray().__dlpack__
        #info=dlpack.todict(np.ctypeslib.as_array(cast(plane.buffer_ptr,POINTER(c_byte)),
        #                                shape=(plane.height, plane.width)).__dlpack__())['dl_tensor']
        ## we have to use stride_tricks, which is mentionned as being dangerous!
        _buf=np.ctypeslib.as_array(cast(plane.buffer_ptr,POINTER(c_byte)),
                                        shape=(1,plane.buffer_size))
        info=dlpack.todict(np.lib.stride_tricks.as_strided(_buf,
                                                           shape=(plane.height, plane.width),
                                                           strides=(plane.line_size, 1),
                                                           ).__dlpack__())['dl_tensor']

    height,width=info['shape'][0],info['shape'][1]
    if width <= 0:
        raise ValueError(f'__gl_unpack__: non-positive plane width {width}')
    stride=info['strides'][0] if info['strides'] else list(itertools.accumulate(info['shape'][1:],lambda a,b:a*b))[-1]
    n_components=info['shape'][2] if len(info['shape'])>2 else max(1, stride//width)
    # if True or len(info['shape'])<3:
    #     stride=info['strides'][0] if info['strides'] else width
    #     n_components=stride//width  # info['shape'][2] if len(info['shape])>2 else 1
    # else: # numpy case
    #     n_components=info['shape'][2]
    #     stride=width*n_components
    width_in_bytes=stride       #*n_components
    size_in_bytes=width_in_bytes*height
    ptr=info['data']
    device_id=info['device']['device_id']
    ## pydlpack 0.2.1: device_type is a string; only DLCPU and DLCUDA are handled,
    ## anything else (DLROCM, DLOPENCL, ...) would be misread as a host pointer
    _dev = info['device']['device_type']
    if _dev == 'DLCUDA':
        device_type = 2
    elif _dev == 'DLCPU':
        device_type = 1
    else:
        raise RuntimeError(f'__gl_unpack__: unsupported dlpack device {_dev!r} '
                           f'(only DLCPU and DLCUDA are handled)')
    #typestr=info['dtype']
    def __dlpack_dtype_to_typestr(dtype):
        base={'DLUInt':'u','DLInt':'i','DLFloat':'f'}.get(dtype['code'])
        if base is None: ## dict.get returns None if key is missing
            return None
        return f"{'|' if dtype['bits']<=8 else '<'}{base}{dtype['bits']//8}"
    typestr=__dlpack_dtype_to_typestr(info['dtype'])
    return gl_unpack_info(height=height,
                          width=width,
                          stride=stride,
                          components=n_components,
                          width_in_bytes=width_in_bytes,
                          size_in_bytes=size_in_bytes,
                          ptr=ptr,
                          device_id=device_id,
                          device_type=device_type,
                          typestr=typestr
                          )

_REPACK_BUF = None


def _repack_buffer(size):
    global _REPACK_BUF
    if _REPACK_BUF is None or _REPACK_BUF.nbytes < size:
        _REPACK_BUF = np.empty(max(size, 1 << 15), np.uint8)
    return _REPACK_BUF


def dlpack_to_pbo(info,pbo,offset,dst_stride=None):
    if dst_stride is None:
        dst_stride = info.stride
    if info.device_type==1:  ## data is on cpu
        if dst_stride == info.stride:
            glBufferSubData(GL_PIXEL_UNPACK_BUFFER,
                                offset,
                                #info.stride * info.height,
                                info.width_in_bytes*info.height,
                                cast(info.ptr,POINTER(c_byte))
                                )
        else:
            repack = _repack_buffer(dst_stride * info.height)
            repacked = np.ctypeslib.as_array(cast(repack.ctypes.data, POINTER(c_byte)),
                                             shape=(info.height, dst_stride))
            src = np.lib.stride_tricks.as_strided(
                np.ctypeslib.as_array(cast(info.ptr, POINTER(c_byte)),
                                      shape=(info.stride * info.height,)),
                shape=(info.height, min(info.stride, dst_stride)),
                strides=(info.stride, 1))
            repacked[:, :src.shape[1]] = src
            if repacked.shape[1] > src.shape[1]:
                repacked[:, src.shape[1]:] = 0
            glBufferSubData(GL_PIXEL_UNPACK_BUFFER, offset,
                            dst_stride * info.height,
                            cast(repack.ctypes.data, POINTER(c_byte)))
    elif info.device_type==2:
        if CUDA_API is None:
            raise RuntimeError('dlpack_to_pbo: CUDA plane but no CUDA backend '
                               '(neither pycuda nor cuda-python is importable)')
        with CUDAMappedPBOPtr(pbo) as pbo_ptr:
            cuda_memcpy_2d(src=info.ptr,
                           dst=pbo_ptr+offset,
                           width=dst_stride if dst_stride else info.width_in_bytes,
                           height=info.height,
                           spitch=info.stride,
                           dpitch=dst_stride if dst_stride else info.stride
                           )

def _gl_check_shader(shader, kind):
    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        log=glGetShaderInfoLog(shader)
        raise RuntimeError(f"{kind} shader compile failed:\n{log}")

def _gl_check_program(program):
    if not glGetProgramiv(program, GL_LINK_STATUS):
        log=glGetProgramInfoLog(program)
        raise RuntimeError(f"program link failed:\n{log}")
