import numpy as np
import cuda.bindings.driver as cuda
import cuda.bindings.runtime as cudart   ## only for the cudaMemcpyKind enum constants
from cuda.core import GraphicsResource

##
## thin wrappers around cuda-python (driver-API level) and pycuda
##
## IMPORTANT: everything here uses the DRIVER api in whatever context is
## current on the thread (a primary one is created if none).
## The RUNTIME api (cudart.cudaMalloc/cudaMemcpy*) would initialize the
## device PRIMARY context, after which PyAV's hwaccel context creation fails
## with Errno 95 (EOPNOTSUPP) — so never call runtime api in-process.
##

def _check(err, what):
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed with error {err}")


def _ensure_context(device_id=0):
    """cuInit, then adopt the thread's current context; if none, create a
    fresh one. flags=0 makes it the device's PRIMARY context (CU_CTX_NON_PRIMARY
    exists in no installed driver header); callers that want the primary left
    alone for PyAV's hwaccel must have their own context current already.
    Returns the context that was current before the call (or the new one)."""
    err, = cuda.cuInit(0)
    _check(err, "cuInit")
    err, cur = cuda.cuCtxGetCurrent()
    if cur is None or int(cur) == 0:
        ## cuCtxCreate(flags, dev) -> (err, pctx) in cuda-python 12.9.6; the
        ## old 3-arg form (pctx, flags, dev) raises a TypeError at call time
        err, ctx = cuda.cuCtxCreate(0, cuda.CUdevice(device_id))
        _check(err, "cuCtxCreate")
        cuda.cuCtxSetCurrent(ctx)
        cur = ctx
    return cur


class GPUArray:
    def __init__(self, size, dtype=np.uint8, device_id=0):
        dtype = np.dtype(dtype)
        h, w = size[0], size[1]
        _ensure_context(device_id)
        ## cuMemAllocPitch in cuda.bindings is unreliable for some element
        ## sizes (INVALID_VALUE), so allocate manually with a 256B-aligned pitch
        pitch = (w * dtype.itemsize + 255) & ~255
        err, ptr = cuda.cuMemAlloc(pitch * h)
        _check(err, "cuMemAlloc")
        self.ptr = int(ptr)
        self.device_id = device_id
        self.width = w
        self.height = h
        self.strides = (pitch, dtype.itemsize) ## assert self.strides[1]==1
        self.dtype = dtype.str
        self._itemsize = dtype.itemsize

    def __del__(self):
        try:
            if getattr(self, "ptr", None) is not None:
                cuda.cuMemFree(cuda.CUdeviceptr(self.ptr))
                self.ptr = None
        except Exception:
            pass

    @property
    def __cuda_array_interface__(self):
        return {'shape': (self.height, self.width),
                'typestr': self.dtype,
                'data': (self.ptr, False),
                'strides': self.strides,
                'stream': None,
                'version': 3
                }


class CUDAMappedPBOPtr:
    def __init__(self, pbo, device_id=0):
        self.pbo = pbo
        ## adopt the current context (pycuda session, PyAV hwaccel, ...);
        ## cuda-python's Device.set_current() would switch to its own context
        self._prev_ctx = _ensure_context(device_id)
        self.stream = None   ## default stream of the adopted context
        self.resource = GraphicsResource.from_gl_buffer(pbo, flags="write_discard")

    def __enter__(self):
        buffer = self.resource.map()
        return buffer.handle

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.resource.unmap()
        ## cuda-python's map() may switch the thread's current context and
        ## leave it switched; restore it so the buffer's context stays current
        ## (required by PyAV's from_dlpack validation)
        cuda.cuCtxSetCurrent(self._prev_ctx)

    def __del__(self):
        try:
            self.resource.unregister()
        except Exception:
            pass


def cuda_memcpy_2d(src, dst, width, height, spitch, dpitch,
                   kind=cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, **kwargs):
    copy = cuda.CUDA_MEMCPY2D()
    copy.WidthInBytes = width
    copy.Height = height
    copy.srcPitch = spitch
    copy.dstPitch = dpitch
    k = cudart.cudaMemcpyKind
    if kind == k.cudaMemcpyDeviceToDevice:
        copy.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        copy.srcDevice = src
        copy.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        copy.dstDevice = dst
    elif kind == k.cudaMemcpyHostToDevice:
        copy.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_HOST
        copy.srcHost = src
        copy.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        copy.dstDevice = dst
    elif kind == k.cudaMemcpyDeviceToHost:
        copy.srcMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE
        copy.srcDevice = src
        copy.dstMemoryType = cuda.CUmemorytype.CU_MEMORYTYPE_HOST
        copy.dstHost = dst
    else:
        raise ValueError(f"unsupported cudaMemcpy kind {kind}")
    err, = cuda.cuMemcpy2D(copy)
    _check(err, "cuMemcpy2D")


def selftest(device_id=0):
    """Exercise GPUArray alloc, pitched H2D/D2D/D2H copies and dlpack export
    (via __cuda_array_interface__). Returns the verified host array.
    Run in a subprocess if the caller holds its own CUDA context."""
    import numpy as np
    _ensure_context(device_id)
    h, w = 8, 16
    src = GPUArray((h, w), dtype=np.uint8, device_id=device_id)
    dst = GPUArray((h, w), dtype=np.uint8, device_id=device_id)
    host = (np.arange(h * w).reshape(h, w) * 7 % 256).astype(np.uint8)
    ## pitched buffers: all copies must be 2D (pitch can exceed width)
    k = cudart.cudaMemcpyKind
    cuda_memcpy_2d(src=host.ctypes.data, dst=src.ptr, width=w, height=h,
                   spitch=w, dpitch=src.strides[0], kind=k.cudaMemcpyHostToDevice)
    cuda_memcpy_2d(src=src.ptr, dst=dst.ptr, width=w, height=h,
                   spitch=src.strides[0], dpitch=dst.strides[0])
    out = np.empty((h, w), dtype=np.uint8)
    cuda_memcpy_2d(src=dst.ptr, dst=out.ctypes.data, width=w, height=h,
                   spitch=dst.strides[0], dpitch=w, kind=k.cudaMemcpyDeviceToHost)
    if not np.array_equal(out, host):
        raise RuntimeError("selftest: pitched D2D copy mismatch")
    import dlpack
    info = dlpack.todict(dlpack.asdlpack(src).__dlpack__())['dl_tensor']
    if str(info['device']['device_type']) != 'DLCUDA' or tuple(info['shape']) != (h, w):
        raise RuntimeError(f"selftest: bad dlpack export: device={info['device']} "
                           f"shape={info['shape']}")
    return out
