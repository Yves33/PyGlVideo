# Rules for coding agents

## Environment
- Always use the `videogpu` Conda environment: `source ~/miniforge3/bin/conda activate videogpu`, `conda run -n videogpu python ...`, or `/home/yves/miniforge3/envs/videogpu/bin/python`.
- Never check whether specific modules are installed; assume they are present and functional.

## Stack
- Stack is fixed: `imgui_bundle` + `moderngl` + PyAV (`av`) + pyCUDA. Do not add other GUI/GL/video/CUDA libraries without asking.
- moderngl needs an active OpenGL 3.3+ context; guard every GL object behind a context check.
- PyAV decode loops must release every packet and frame; enable `av` logging in debug builds.
- pyCUDA: precompile kernels at startup; pass device buffers explicitly.

## imgui_bundle + OpenGL + PyAV + pyCUDA pipeline
- Import `imgui_bundle` before PyOpenGL/glfw so it configures the window backend.
- Never call `pycuda.autoinit` at module top level; initialize the CUDA/GL context (`pycuda.gl.make_context(cuda.Device(0))`) inside `runner_params.callbacks.post_init`, after the OpenGL context exists. Detach/pop it in `before_exit`.
- Use `imgui_bundle` imports and snake_case API (`imgui.image(...)`, `imgui.WindowFlags_.no_scrollbar`); unpack tuple returns (`changed, val = imgui.slider_float(...)`).
- For hw decode: pass `hwaccel=av.codec.hwaccel.HWAccel(device_type="cuda", current_ctx=True)` to `av.open()` on the shared CUDA context.
- For CUDA frames, read raw pointers: `frame.planes[0].buffer_ptr` / `frame.planes[1].buffer_ptr`, with `line_size` as pitch. Never call `.to_ndarray()` on a `cuda` frame.
- NV12 textures: luma as `GL_R8` at full resolution, chroma as `GL_RG8` at half resolution. Register with `pycuda.gl.RegisteredImage`, map per frame, copy with `cuda.Memcpy2D()`.
- Render YUV to an RGB FBO (`GL_RGBA8`, BT.709/BT.601 fragment shader) before `imgui.image(...)`; ImGui cannot sample multi-plane YUV.
- PyAV: use `import av`, open with `with av.open(path) as container:`, demux/decode via `container.demux(stream)` + `packet.decode()`; flush encoders with `for packet in stream.encode(): container.mux(packet)`.
- Cleanup: unregister CUDA resources, delete GL textures/FBOs, detach the CUDA context.

## Tooling
- There is no `apply_patch` tool. Edit files with exact old/new string edits, or write new files.

## Verification (after every change)
- Run tests: `timeout 8 conda run -n videogpu python -m pytest -x`; smoke run: `timeout 8 conda run -n videogpu python <entrypoint>`; headless GUI: `xvfb-run -a timeout 8 ...`.
- Type-check: `python -m mypy src`.
- Always wrap runs in `timeout`; never run unbounded commands. Read full stdout/stderr; on failure diagnose, fix, re-run (max 3 attempts, then stop and report).
- Never claim a change works without a successful run, and never claim a file changed unless the edit/write call was actually made.
