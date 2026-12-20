"""Minimal GLFW demo: decode a video file into an OpenGL texture and display it.

No imgui, no audio. Usage:

    TEST_VIDEO_FILE=/path/to/video.mp4 python minimal_glfw.py
    python minimal_glfw.py /path/to/video.mp4 [backend]     # backend: auto|av|vali|pil

Env knobs: TEST_VIDEO_FILE (input), BACKEND (default 'auto'), MAX_FRAMES
(optional, quit after N frames — for smoke testing). ESC or window close quits.
"""
import os
import sys
import time

import glfw
import numpy as np
from OpenGL.GL import *

from pyglvideo import FrameGrabber, GLBridge

VERT = """
#version 330 core
out vec2 uv;
void main(void) {
    const vec2 v[6] = vec2[6](vec2(-0.5,0.5), vec2(0.5,0.5), vec2(0.5,-0.5),
                              vec2(-0.5,0.5), vec2(0.5,-0.5), vec2(-0.5,-0.5));
    uv = v[gl_VertexID] + 0.5;
    gl_Position = vec4(2.0*v[gl_VertexID], 0.0, 1.0);
}
"""
FRAG = """
#version 330 core
uniform sampler2D tex0;
in vec2 uv;
out vec4 color;
void main(void) { color = texture(tex0, uv); }
"""


def compile_program():
    def shader(kind, src):
        s = glCreateShader(kind)
        glShaderSource(s, src)
        glCompileShader(s)
        if not glGetShaderiv(s, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(s))
        return s
    vs, fs = shader(GL_VERTEX_SHADER, VERT), shader(GL_FRAGMENT_SHADER, FRAG)
    p = glCreateProgram()
    glAttachShader(p, vs)
    glAttachShader(p, fs)
    glLinkProgram(p)
    if not glGetProgramiv(p, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(p))
    glDeleteShader(vs)
    glDeleteShader(fs)
    return p


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TEST_VIDEO_FILE")
    if not src:
        print("set TEST_VIDEO_FILE or pass the video path as argv[1]")
        return 1
    backend = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("BACKEND", "auto")
    max_frames = int(os.environ.get("MAX_FRAMES", "0")) or None

    if not glfw.init():
        print("glfw.init() failed")
        return 1
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(960, 540, "PyGLVideo minimal", None, None)
    if not win:
        print("glfw.create_window failed")
        glfw.terminate()
        return 1
    glfw.make_context_current(win)
    glfw.swap_interval(1)   ## vsync

    grabber = FrameGrabber(backend=backend)
    grabber.load(src)
    grabber.readframe()     ## prime first frame to learn the size
    W, H = grabber.width, grabber.height
    glfw.set_window_size(win, W, H)

    ## texture the bridge renders into
    player_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, player_tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glBindTexture(GL_TEXTURE_2D, 0)

    bridge = GLBridge(grabber, player_tex)
    program = compile_program()
    vao = glGenVertexArrays(1)

    frame_delta = 1.0 / float(grabber.frames_per_sec)
    n = 0
    t0 = time.perf_counter()
    while not glfw.window_should_close(win):
        if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS:
            break
        if grabber.readframe():
            bridge.blit()
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(0, 0, W, H)
            glUseProgram(program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, player_tex)
            glUniform1i(glGetUniformLocation(program, b"tex0"), 0)
            glBindVertexArray(vao)
            glDrawArrays(GL_TRIANGLES, 0, 6)
            glfw.swap_buffers(win)
            n += 1
        glfw.poll_events()
        ## pace to the stream's frame rate
        elapsed = time.perf_counter() - t0
        target = n * frame_delta
        if target > elapsed:
            time.sleep(min(target - elapsed, frame_delta))
        if max_frames and n >= max_frames:
            break

    bridge.release()
    grabber.close()
    glfw.destroy_window(win)
    glfw.terminate()
    print(f"played {n} frames from {src} (backend={grabber.backend})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
