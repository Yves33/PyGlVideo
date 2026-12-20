## PyGLVideo

### About

A utility python library to display video files in OpenGL textures and record openGL textures into video files. The library can optionally perform GPUdecode->openGL->GPUencode without copying data to the CPU (which is its main interest).

### Requirements

The library supports two backends (PyAV and Vali), at least one must be installed. PyAV is required for recording (although VALI can be used to encode frames, PyAV is required to mux encoded packets to file)

+ PyopenGL
+ [PyAV](https://github.com/pyav-org/pyav) (at least version 17 is required for __dlpack__ support)

For hardware decode/encode and direct GPU<->GL transfer, you will need the following

+ [Vali](https://github.com/RomanArzumanyan/VALI) (optional, depends on the backend)
+ [pycuda](https://github.com/inducer/pycuda) compiled with openGL support (the distributed versions on conda and pip do not have GL support)
+ [cuda-python](https://github.com/nvidia/cuda-python) and [cuda-core] can be used as an alternative to pycuda. the versions available on Pypi have built-in GL support. packages get installed separately with pip (pip install cuda-python[all] cuda-core)
+ [dlpack](https://github.com/pearu/pydlpack)

Set the environment variable `PYGLVIDEO_CUDA_API=PYCUDA` or `CUDAPYTHON` to force which CUDA wrapper is used for the GPU<->GL transfers; by default pycuda is preferred when importable, otherwise cuda-python.

For the demo program:  

+ [moderngl](https://github.com/moderngl/moderngl) and [moderngl-window](https://github.com/moderngl/moderngl-window)
+ imgui (either [pyimgui](https://github.com/pyimgui/pyimgui) or [imgui-bundle](https://github.com/pthom/imgui_bundle))

### Installation & usage

Just drop the pyglvideo folder in your repo. Minimal decode -> texture example:

    from pyglvideo import FrameGrabber, GLBridge

    g = FrameGrabber(backend='auto')       # auto resolves: vali -> av -> pil
    g.load('clip.mp4')
    g.readframe()
    tex = ...                              # your OpenGL texture (glo id)
    GLBridge(g, tex).blit()                # decoded planes -> texture; pixel format auto-detected

Recording an OpenGL texture:

    from pyglvideo import FrameRecorder
    rec = FrameRecorder('out.mp4', width, height, backend='av', codec='h264_nvenc')
    rec.putframe(bridge.planes)            # see the plane contracts below
    rec.close()

`backend='auto'` resolves to vali -> av -> pil for FrameGrabber, and av -> vali for FrameRecorder; an unknown or unavailable backend raises ValueError.

Running the demo (test_framegrabber.py) requires the environment variable TEST_VIDEO_FILE pointing to a valid video/image; recordings are written to ../output_<backend>.mp4.

### Experimental glbridge

A refactored glbridge (shared base classes + declarative plane tables) is available under pyglvideo.experimental:

    from pyglvideo import GLBridge                  # stable
    from pyglvideo.experimental import GLBridge     # experimental

Both expose the same classes (GLBridge, GLBridgeNV12/YUV420/RGB, CudaBridgeNV12/RGB, GLBridgeOneshot). The test suite runs every bridge test against both implementations.

### Frame plane contracts

FrameRecorder.putframe takes a tuple of planes:

+ AV backend: `(rgb,)` with a CPU array, or `(y, uv)` NV12 planes on CPU or GPU.
+ VALI backend: `(rgb,)` on CPU or GPU (converted to NV12 on the GPU), or `(y, uv)` CUDA NV12 planes — merged into a single NV12 GPU surface and encoded directly, skipping the RGB->NV12 conversion.

`CudaBridgeNV12(...).planes` returns exactly such a `(y, uv)` pair (dlpack objects when `target='cuda'`).

### Running the tests

    python -m pytest tests/ -q

Markers: `gl` tests need an active OpenGL context — for CUDA-GL interop a real NVIDIA X display is required (xvfb/llvmpipe is not enough); `gpu` tests need CUDA/NVDEC. To run the whole suite against the cuda-python wrapper instead of pycuda:

    PYGLVIDEO_CUDA_API=CUDAPYTHON python -m pytest tests/ -q

### Notes

+ The file moderngl_window_integrations_imgui_bundle.py is a pending pull release for compatibility between moderngl-window and imgui-bundle.
+ Using direct gpu<->gl transfers becomes interesting for hi-res videos (4k and more). With equirectangular videos (5660x2880), my setup (RTX3060) reaches:

  |decode  | color convert | fps  |   notes     |
  |--------|---------------|------|-----------  |
  |hardware| hardware (gl) | ~250 |av or vali   |
  |software| hardware (gl) | ~110 |av only      |
  |hardware| software (cpu)| ~40  |av           |
  |software| software (cpu)| ~70  |av           |
  
  Don't expect major speed improvements with low/medium resolution videos.
  Not surprisingly, hardware decoding with software color conversion is the slowest, due to gpu->cpu->gpu memory transfers.  
+ Consider the library as beta software
+ When using full hardware pipelines, vali and av backends achieve comparable speed. In my experience, VALI is slower when decoding multiple streams at the same time.
+ CUDA context ordering: PyAV's hwaccel context creation fails with Errno 95 if the CUDA primary context was already initialized in the process (e.g. by cuda-python runtime-API calls such as cudart.cudaMalloc before the first hwaccel decode). pycuda uses non-primary contexts and is safe; with cuda-python, let pyglvideo initialize the context first — its wrapper uses the driver API with a non-primary fallback.
