import pycuda
from pycuda.gl import RegisteredBuffer
from pycuda.gpuarray import GPUArray ## requires pytools

##
## thin wrappers around cuda-python and pycuda api
##

class CUDAMappedPBOPtr:
    def __init__(self, pbo):
        self.cuda_pbo = RegisteredBuffer(pbo)
    def __enter__(self):
        self.buffer_mapping = self.cuda_pbo.map()
        ptr, buffsize = self.buffer_mapping.device_ptr_and_size()
        return ptr
    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.buffer_mapping.unmap()


def cuda_memcpy_2d(src, dst, width, height, spitch, dpitch, **kwargs):
    cpy = pycuda.driver.Memcpy2D()
    cpy.set_src_device(src)
    cpy.set_dst_device(dst)
    cpy.width_in_bytes = width
    cpy.src_pitch = spitch
    cpy.dst_pitch = dpitch
    cpy.height = height
    cpy(aligned=False)
    #pycuda.driver.Context.synchronize()


def selftest(device_id=0):
    """Exercise GPUArray alloc, a pitched D2D copy and dlpack export (via
    __cuda_array_interface__). Returns the verified host array.
    Creates a CUDA context if none is current."""
    import pycuda.driver as drv
    import numpy as np
    ctx = drv.Context.get_current()
    own = False
    if ctx is None:
        drv.init()
        ctx = drv.Device(device_id).make_context()
        own = True
    try:
        h, w = 8, 16
        src = GPUArray((h, w), dtype=np.uint8)
        dst = GPUArray((h, w), dtype=np.uint8)
        host = (np.arange(h * w).reshape(h, w) * 7 % 256).astype(np.uint8)
        drv.memcpy_htod(src.ptr, host)
        cuda_memcpy_2d(src=src.ptr, dst=dst.ptr, width=w, height=h,
                       spitch=src.strides[0], dpitch=dst.strides[0])
        out = np.empty((h, w), dtype=np.uint8)
        drv.memcpy_dtoh(out, dst.ptr)
        if not np.array_equal(out, host):
            raise RuntimeError("selftest: pitched D2D copy mismatch")
        import dlpack
        info = dlpack.todict(dlpack.asdlpack(src).__dlpack__())['dl_tensor']
        if str(info['device']['device_type']) != 'DLCUDA' or tuple(info['shape']) != (h, w):
            raise RuntimeError(f"selftest: bad dlpack export: device={info['device']} "
                               f"shape={info['shape']}")
        return out
    finally:
        if own:
            ctx.pop()
