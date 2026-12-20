"""Selftests for both CUDA wrapper modules (pycuda and cuda-python).

Both interfaces must be importable in the videogpu env. Each module's
selftest() exercises GPUArray alloc, pitched D2D copies and dlpack
export; it is run in a subprocess because CUDA contexts are per-process
and must not pollute the pytest process (GL-interop tests included).
GL-PBO mapping (CUDAMappedPBOPtr) is covered by the gl-marked encode
tests in test_encode_gl.py.
"""
import subprocess
import sys

import pytest


def _run_selftest(module):
    r = subprocess.run(
        [sys.executable, "-c",
         f"from pyglvideo.{module} import selftest; selftest()"],
        capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"{module}.selftest() failed:\n{r.stderr}"


def test_both_cuda_apis_importable():
    import pycuda.driver  # noqa: F401
    import pycuda.gl  # noqa: F401
    import cuda.bindings.runtime  # noqa: F401
    import cuda.core  # noqa: F401


@pytest.mark.gpu
def test_pycuda_wrap_selftest(cuda_available):
    if not cuda_available:
        pytest.skip("CUDA not available")
    _run_selftest("cuda_wrap_pycuda_utils")


@pytest.mark.gpu
def test_cudapython_wrap_selftest(cuda_available):
    if not cuda_available:
        pytest.skip("CUDA not available")
    _run_selftest("cuda_wrap_cudapython_utils")
