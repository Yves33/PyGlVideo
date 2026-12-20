"""Experimental glbridge: base-class + declarative plane-spec implementation.

Same public classes and behavior as pyglvideo.glbridge (which stays frozen),
but the per-format boilerplate (quad VAO, shaders, FBO/texture/PBO creation,
release, blit loops) lives in two base classes; a format is declared as a
plane table + fragment shader instead of a full class copy.

Module-local registry: GLBridge._mk_impl dispatches to the classes defined
HERE, never to pyglvideo.glbridge's. Shared low-level helpers come from
pyglvideo._glcommon, so PYGLVIDEO_CUDA_API behaves identically.

Plane spec (cuda bridges, gl texture -> buffers):
    name      attribute/buffer key ('y', 'uv', 'rgb')
    wdiv/hdiv plane size = frame (width//wdiv, height//hdiv)
    gl_format GL_RED / GL_RG / GL_RGB (texture + readback format)
    frag      fragment shader sampling 'rgbtex'; None => direct glGetTexImage
              readback of src_texture (no FBO pass)

Tex spec (gl bridges, player planes -> gl textures):
    attr      texture attribute name ('ytex', 'utex', 'vtex')
    unit      texture unit the sampler binds to
    gl_format upload format (GL_RED / GL_RG / GL_RGB)
    wdiv/hdiv upload size = frame (width//wdiv, height//hdiv)
    rowlen    'stride' -> UNPACK_ROW_LENGTH = plane stride
              'stride//uv_scale' -> chroma of a merged/2-plane nv12
    offset    'cum' -> cumulative sum of previous planes' size_in_bytes
              'merged_uv' -> nv12 special: stride*height of the y plane when a
                             single merged plane is given, else cumulative
"""
from collections import namedtuple

import ctypes
from ctypes import c_void_p, c_byte, POINTER, cast

import numpy as np
import itertools
import dlpack
from OpenGL.GL import *

from .._glcommon import (GPUArray, CUDAMappedPBOPtr, cuda_memcpy_2d, CUDA_API,
                         gl_unpack_info, __gl_unpack__, dlpack_to_pbo,
                         _gl_check_shader, _gl_check_program)

__all__ = ['GLBridgeRGB', 'GLBridgeYUV420', 'GLBridgeNV12', 'GLBridgeOneshot',
           'CudaBridgeNV12', 'CudaBridgeRGB', 'GLBridge',
           'GPUArray', 'CUDAMappedPBOPtr', 'cuda_memcpy_2d', 'CUDA_API',
           'gl_unpack_info', '__gl_unpack__', 'dlpack_to_pbo',
           '_gl_check_shader', '_gl_check_program']

_GLCOMP = {GL_RED: 1, GL_RG: 2, GL_RGB: 3, GL_RGBA: 4}

VERTEX_SHADER_SOURCE = """
    #version 330 core
    in vec3 a_position;
    in vec2 a_uv;
    out vec2 uv;
    void main( void)
    {
    // Declare a hard-coded array of positions
    const vec2 vertices[6] = vec2[6](vec2(-0.5, 0.5),
                                     vec2( 0.5, 0.5),
                                     vec2( 0.5, -0.5),
                                     vec2(-0.5, 0.5),
                                     vec2( 0.5, -0.5),
                                     vec2(-0.5, -0.5));
    // Index into our array using gl_VertexID
    uv=vertices[gl_VertexID]+vec2(0.5,0.5);
    gl_Position = vec4(2*vertices[gl_VertexID],1.0,1.0);
    }
    """

FRAG_NV12_Y = """
    #version 330 core
    uniform sampler2D rgbtex;
    in vec2 uv;
    out vec4 color;
    void main(void)
    {
        float y, u, v;
        vec4 rgba=texture(rgbtex, uv);
        y= 0.257*rgba.r + 0.504*rgba.g +0.098*rgba.b;
        y=clamp(y,0.0,1.0);
        color = vec4(y,0.0,0.0,1.0);
    }
    """

FRAG_NV12_UV = """
    #version 330 core
    uniform sampler2D rgbtex;
    in vec2 uv;
    out vec4 color;
    void main(void)
    {
        float y, u, v;
        vec4 rgba=texture(rgbtex, uv);
        v= 0.439*rgba.r - 0.368*rgba.g - 0.071*rgba.b + 0.5;
        u=-0.148*rgba.r - 0.291*rgba.g + 0.439*rgba.b + 0.5;
        u=clamp(u,0.0,1.0);
        v=clamp(v,0.0,1.0);
        color = vec4(u,v,0.0,1.0);
    }
    """

FRAG_TO_RGB = """
    #version 330 core
    {samplers}
    uniform float sContrastValue;
    uniform float sBrightnessValue;
    in vec2 uv;
    out vec4 color;
    void main(void)
    {
        float r, g, b, y, u, v;
        {fetch}
        r = y + 1.13983*v;
        g = y - 0.39465*u - 0.58060*v;
        b = y + 2.03211*u;
        r = r * sContrastValue + sBrightnessValue;
        g = g * sContrastValue + sBrightnessValue;
        b = b * sContrastValue + sBrightnessValue;
        r = clamp(r, 0.0, 1.0);
        g = clamp(g, 0.0, 1.0);
        b = clamp(b, 0.0, 1.0);
        color = vec4(r,g,b,1.0);
    }
    """


def _frag_to_rgb(samplers_fetch):
    """Build the composite fragment shader from (sampler decls, fetch code)."""
    samplers, fetch = samplers_fetch
    return FRAG_TO_RGB.replace('{samplers}', samplers).replace('{fetch}', fetch)


FRAG_NV12 = _frag_to_rgb((
    "uniform sampler2D ytex;\n    uniform sampler2D utex;",
    "y=texture(ytex, uv).r;\n"
    "        u=texture(utex, uv).r-0.5;\n"
    "        v=texture(utex, uv).g-0.5;"))

FRAG_YUV420 = _frag_to_rgb((
    "uniform sampler2D ytex;\n    uniform sampler2D utex;\n    uniform sampler2D vtex;",
    "y=texture(ytex, uv).r;\n"
    "        u=texture(utex, uv).r-0.5;\n"
    "        v=texture(vtex, uv).r-0.5;"))


def _compile_program(frag_source):
    vertex_shader = glCreateShader(GL_VERTEX_SHADER)
    glShaderSource(vertex_shader, VERTEX_SHADER_SOURCE)
    glCompileShader(vertex_shader)
    _gl_check_shader(vertex_shader, "vertex")
    fragment_shader = glCreateShader(GL_FRAGMENT_SHADER)
    glShaderSource(fragment_shader, frag_source)
    glCompileShader(fragment_shader)
    _gl_check_shader(fragment_shader, "fragment")
    program = glCreateProgram()
    glAttachShader(program, vertex_shader)
    glAttachShader(program, fragment_shader)
    glLinkProgram(program)
    _gl_check_program(program)
    glDeleteShader(vertex_shader)
    glDeleteShader(fragment_shader)
    return program


def _mk_texture(width, height, gl_internal, gl_format):
    tex = glGenTextures(1)
    glActiveTexture(GL_TEXTURE1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, gl_internal, width, height, 0,
                 gl_format, GL_UNSIGNED_BYTE, None)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex


def _mk_pbo(size, usage=GL_STREAM_READ):
    pbo = GLuint(0)
    glGenBuffers(1, pbo)
    pbo = pbo.value          ## hack to make it work with pyglet
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo)
    glBufferData(GL_PIXEL_UNPACK_BUFFER, size, c_void_p(0), usage)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
    return pbo


_CudaPlane = namedtuple('_CudaPlane',
                        ['name', 'wdiv', 'hdiv', 'gl_format', 'frag'])


class _CudaBridgeBase:
    """gl texture -> per-plane cuda/cpu buffers (encode side).

    Subclasses declare PLANES (tuple of _CudaPlane) and uv_scale.
    """
    PLANES = ()
    uv_scale = 1

    def __init__(self, src_texture, width=None, height=None,
                 px_format='nv12', target='cuda'):
        ## pycuda/gl init requires a valid gl context! Only needed for target='cuda'
        ## (CPU readback via glGetTexImage works on any GL context, no interop).
        if CUDA_API == 'PYCUDA' and target == 'cuda':
            import pycuda.autoinit
            import pycuda.gl.autoinit

        self.src_texture = src_texture
        if width is None or height is None:
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.src_texture)
            self.width = int(glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH))
            self.height = int(glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT))
            glBindTexture(GL_TEXTURE_2D, 0)
        else:
            self.width = width
            self.height = height
        self.px_format = px_format
        ## the bridge may be used only to perform rgb->y+uv transfer, while
        ## keeping everything to the gl side!
        self.target = target     ## if None or False, buffers will not be created
        if self.target == 'cuda' and CUDA_API is None:
            raise RuntimeError(f'{type(self).__name__}: target="cuda" requires a CUDA backend '
                               f'(pycuda or cuda-python), but neither is importable')
        self._program = {}
        self._texloc = {}
        self._tex = {}
        self._fbo = {}
        self._pbo = {}
        self._pbosize = {}
        self._buf = {}
        self.vao = None
        self._released = False
        self.mkshaders()
        self.mktextures()
        if self.target:
            self.mkbuffers()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def _row_bytes(self, spec):
        return (self.width // spec.wdiv) * _GLCOMP[spec.gl_format]

    def _plane_shape(self, spec):
        return (self.height // spec.hdiv, self._row_bytes(spec))

    def mkshaders(self):
        for spec in self.PLANES:
            if spec.frag is None:
                continue
            self._program[spec.name] = _compile_program(spec.frag)
            self._texloc[spec.name] = glGetUniformLocation(self._program[spec.name],
                                                           b'rgbtex')

    def mktextures(self):
        for spec in self.PLANES:
            if spec.frag is None:
                continue
            self._tex[spec.name] = _mk_texture(self.width // spec.wdiv,
                                               self.height // spec.hdiv,
                                               spec.gl_format, spec.gl_format)
            fbo = glGenFramebuffers(1)
            glBindFramebuffer(GL_FRAMEBUFFER, fbo)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self._tex[spec.name])
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                   GL_TEXTURE_2D, self._tex[spec.name], 0)
            glBindTexture(GL_TEXTURE_2D, 0)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            self._fbo[spec.name] = fbo
        ## even if we are rendering without a vao, we must bind an empty vao
        self.vao = glGenVertexArrays(1)

    def mkbuffers(self):
        for spec in self.PLANES:
            self._pbosize[spec.name] = self._row_bytes(spec) * (self.height // spec.hdiv)
            self._pbo[spec.name] = _mk_pbo(self._pbosize[spec.name])
            if self.target == 'cuda':
                self._buf[spec.name] = GPUArray(self._plane_shape(spec), np.uint8)
            elif self.target == 'cpu':
                self._buf[spec.name] = np.empty(self._plane_shape(spec), np.uint8)

    def blit(self):
        vp = glGetIntegerv(GL_VIEWPORT)
        for spec in self.PLANES:
            if spec.frag is not None:
                ## shader pass: render src_texture into the plane's fbo texture
                glBindFramebuffer(GL_FRAMEBUFFER, self._fbo[spec.name])
                glUseProgram(self._program[spec.name])
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.src_texture)
                glUniform1i(self._texloc[spec.name], 0)
                glBindVertexArray(self.vao)
                glViewport(0, 0, self.width // spec.wdiv, self.height // spec.hdiv)
                glDrawArrays(GL_TRIANGLES, 0, 6)
                glBindTexture(GL_TEXTURE_2D, 0)
                glBindVertexArray(0)
                if self.target:
                    ## readback into the pbo (orphaned each blit)
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, self._pbo[spec.name])
                    glBufferData(GL_PIXEL_PACK_BUFFER, self._pbosize[spec.name],
                                 None, GL_STREAM_READ)
                    glActiveTexture(GL_TEXTURE0)
                    glBindTexture(GL_TEXTURE_2D, self._tex[spec.name])
                    glGetTexImage(GL_TEXTURE_2D, 0, spec.gl_format, GL_UNSIGNED_BYTE,
                                  ctypes.c_void_p(0))
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
                glBindFramebuffer(GL_FRAMEBUFFER, 0)
            else:
                ## direct readback of src_texture (no shader pass)
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.src_texture)
                if self.target == 'cuda':
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, self._pbo[spec.name])
                    glGetTexImage(GL_TEXTURE_2D, 0, spec.gl_format, GL_UNSIGNED_BYTE, 0)
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
                elif self.target == 'cpu':
                    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
                    glGetTexImage(GL_TEXTURE_2D, 0, spec.gl_format, GL_UNSIGNED_BYTE,
                                  ctypes.c_void_p(self._buf[spec.name].ctypes.data))
                glBindTexture(GL_TEXTURE_2D, 0)   ## unbind src_texture — don't leak binding

        ## transfer pbo -> buffers, either numpy or cuda
        if self.target == 'cpu':
            for spec in self.PLANES:
                if spec.frag is None:
                    continue    ## direct readback already filled the numpy buffer
                glBindBuffer(GL_PIXEL_PACK_BUFFER, self._pbo[spec.name])
                glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0,
                                   self._pbosize[spec.name],
                                   ctypes.c_void_p(self._buf[spec.name].ctypes.data))
        elif self.target == 'cuda':
            for spec in self.PLANES:
                with CUDAMappedPBOPtr(self._pbo[spec.name]) as ptr:
                    cuda_memcpy_2d(src=ptr,
                                   dst=self._buf[spec.name].ptr,
                                   spitch=self._row_bytes(spec),
                                   dpitch=self._buf[spec.name].strides[0],
                                   width=self._row_bytes(spec),
                                   height=self.height // spec.hdiv)
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
        glUseProgram(0)
        glViewport(*vp)

    def _plane_out(self, spec):
        if self.target == 'cpu':
            return self._buf[spec.name]
        elif self.target == 'cuda':
            return dlpack.asdlpack(self._buf[spec.name])

    @property
    def planes(self):
        return tuple(self._plane_out(spec) for spec in self.PLANES)

    def release(self):
        if self._released:
            return
        self._released = True
        ## must be explicitly called: __del__ may run after the context is gone
        glUseProgram(0)
        for name, prog in self._program.items():
            glDeleteProgram(prog)
        for tex in self._tex.values():
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, 0)
            if glIsTexture(tex):
                glDeleteTextures(1, np.array([tex]))
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if self._fbo:
            glDeleteFramebuffers(len(self._fbo),
                                  np.array(list(self._fbo.values())))
        if self.vao is not None:
            glDeleteVertexArrays(1, np.array([self.vao]))
            self.vao = None
        if self._pbo:
            glDeleteBuffers(len(self._pbo), np.array(list(self._pbo.values())))
        self._program.clear()
        self._tex.clear()
        self._fbo.clear()
        self._pbo.clear()
        self._buf.clear()


class CudaBridgeRGB(_CudaBridgeBase):
    ## gl rgb texture -> packed rgb buffer (direct readback, no shader pass)
    PLANES = (_CudaPlane('rgb', 1, 1, GL_RGB, None),)
    uv_scale = 1

    def __init__(self, src_texture, width=None, height=None,
                 px_format='rgb', target='cuda'):
        super().__init__(src_texture, width, height, px_format, target)

    @property
    def rgb_plane(self):
        return self._plane_out(self.PLANES[0])

    ## legacy attribute names (stable API)
    @property
    def pbo_rgb(self):
        return self._pbo.get('rgb')

    @property
    def buffer_rgb(self):
        return self._buf.get('rgb')


class CudaBridgeNV12(_CudaBridgeBase):
    # improperly named cuda as it may return numpy or cuda buffers with __dlpack__
    PLANES = (_CudaPlane('y', 1, 1, GL_RED, FRAG_NV12_Y),
              _CudaPlane('uv', 2, 2, GL_RG, FRAG_NV12_UV))

    def __init__(self, src_texture, width=None, height=None,
                 px_format='nv12', target='cuda'):
        self.uv_scale = 2 if px_format == 'nv12' else 1   ## 1 for nv24, nv16 needs per-axis
        super().__init__(src_texture, width, height, px_format, target)

    @property
    def y_plane(self):
        return self._plane_out(self.PLANES[0])

    @property
    def uv_plane(self):
        return self._plane_out(self.PLANES[1])

    ## legacy attribute names (stable API, used by the demo for imgui debug)
    @property
    def ytex(self):
        return self._tex.get('y')

    @property
    def uvtex(self):
        return self._tex.get('uv')

    @property
    def pbo_y(self):
        return self._pbo.get('y')

    @property
    def pbo_uv(self):
        return self._pbo.get('uv')

    @property
    def buffer_y(self):
        return self._buf.get('y')

    @property
    def buffer_uv(self):
        return self._buf.get('uv')


_GLTex = namedtuple('_GLTex',
                    ['attr', 'unit', 'gl_format', 'wdiv', 'hdiv', 'rowlen', 'offset'])


class _GLBridgeBase:
    """player planes -> gl textures -> composite draw into player_texture.

    Subclasses declare TEX_SPECS (per input plane), FRAGMENT (composite
    shader, with sContrastValue/sBrightnessValue uniforms), NPLANES (allowed
    plane counts) and uv_scale.
    """
    TEX_SPECS = ()
    FRAGMENT = None
    NPLANES = ()
    uv_scale = 1

    def __init__(self, player, player_texture, px_format='nv12', dual=False):
        ## pycuda/gl init requires a valid gl context!
        if CUDA_API == 'PYCUDA':
            import pycuda.autoinit
            import pycuda.gl.autoinit

        self.player = player
        self.player_texture = player_texture
        self.dual = dual
        self.px_format = px_format
        self.mkshaders()
        self.mkbuffers()
        if self.dual:
            self.pbos = itertools.cycle([self.pbo1, self.pbo2])
        else:
            self.pbos = itertools.cycle([self.pbo1])
        self.contrast = 1.0
        self.brightness = 0.0
        self.numplanes = -1
        self._released = False

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def mkshaders(self):
        self.program = _compile_program(self.FRAGMENT)
        self._sampler_loc = {}
        for spec in self.TEX_SPECS:
            self._sampler_loc[spec.unit] = glGetUniformLocation(
                self.program, spec.attr.encode())
        self.contrast_loc = glGetUniformLocation(self.program, b'sContrastValue')
        self.brightness_loc = glGetUniformLocation(self.program, b'sBrightnessValue')

    def _div(self, spec):
        ## wdiv/hdiv 0 means "use uv_scale" (chroma planes of nv12/nv24/nv16,
        ## u/v of yuv420/yuv444)
        return spec.wdiv or self.uv_scale

    def mkbuffers(self):
        self._tex = {}
        for spec in self.TEX_SPECS:
            self._tex[spec.attr] = _mk_texture(self.player.width // self._div(spec),
                                               self.player.height // self._div(spec),
                                               spec.gl_format, spec.gl_format)
        ## framebuffer with player_texture as color attachment
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.player_texture)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, self.player_texture, 0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        ## pbo size depends on the pixel format; orphaned before each blit
        self.pbosize = 3 * self.player.width * self.player.height // 2
        self.pbo1 = _mk_pbo(self.pbosize, GL_STREAM_DRAW)
        if self.dual:
            self.pbo2 = _mk_pbo(self.pbosize, GL_STREAM_DRAW)
        ## even if we are rendering without a vao, we must bind an empty vao
        self.vao = glGenVertexArrays(1)

    def _upload_params(self, i, spec, infos):
        """(pbo offset, UNPACK_ROW_LENGTH) for input plane i."""
        if spec.offset == 'merged_uv':
            ## nv12: uv block starts right after the y block
            ## (2-plane: same value, since plane 0's size == stride*height)
            offset = infos[0].stride * self.player.height
        else:
            offset = sum(nfo.size_in_bytes for nfo in infos[:i])
        if spec.rowlen == 'stride':
            rowlen = infos[i].stride
        elif spec.rowlen == 'stride//uv_scale':
            uv_info = infos[1] if len(infos) >= 2 else infos[0]
            rowlen = uv_info.stride // self.uv_scale
        else:
            raise ValueError(f'unknown rowlen mode {spec.rowlen!r}')
        return offset, rowlen

    def blit(self, unit=GL_TEXTURE0):
        self.numplanes = len(self.player.planes)
        if self.numplanes not in self.NPLANES:
            raise ValueError(f"{type(self).__name__} expects planes {self.NPLANES}, "
                             f"got {self.numplanes}")
        vp = glGetIntegerv(GL_VIEWPORT)
        infos = [__gl_unpack__(p) for p in self.player.planes]
        self.pbosize = np.sum([nfo.size_in_bytes for nfo in infos])
        pbo_ = next(self.pbos)
        ## orphaning buffer is often cheaper!
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, self.pbosize, c_void_p(0), GL_STREAM_DRAW)

        dst_offset = 0
        for info in infos:
            dlpack_to_pbo(info, pbo_, dst_offset)
            dst_offset += info.size_in_bytes

        ## upload each plane from the pbo into its texture
        for i, spec in enumerate(self.TEX_SPECS):
            offset, rowlen = self._upload_params(i, spec, infos)
            glActiveTexture(GL_TEXTURE0 + spec.unit)
            glBindTexture(GL_TEXTURE_2D, self._tex[spec.attr])
            glPixelStorei(GL_UNPACK_ROW_LENGTH, rowlen)
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                            self.player.width // self._div(spec),
                            self.player.height // self._div(spec),
                            spec.gl_format, GL_UNSIGNED_BYTE,
                            cast(offset, POINTER(c_byte)))
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

        ## composite draw into player_texture
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glUseProgram(self.program)
        for tex_unit, loc in self._sampler_loc.items():
            glUniform1i(loc, tex_unit)
        glUniform1f(self.contrast_loc, self.contrast)
        glUniform1f(self.brightness_loc, self.brightness)
        glBindVertexArray(self.vao)
        glViewport(0, 0, self.player.width, self.player.height)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glUseProgram(0)                 ## unbind shader program
        glActiveTexture(GL_TEXTURE0)    ## leave active unit at TEXTURE0
        glViewport(*vp)

    def release(self):
        if self._released:
            return
        self._released = True
        ## must be explicitly called: __del__ may run after the context is gone
        glUseProgram(0)
        if getattr(self, 'program', None) is not None:
            glDeleteProgram(self.program)
        for tex in self._tex.values():
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, 0)
            if glIsTexture(tex):
                glDeleteTextures(1, np.array([tex]))
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glDeleteFramebuffers(1, [self.fbo])
        if getattr(self, 'vao', None) is not None:
            glDeleteVertexArrays(1, np.array([self.vao]))
            self.vao = None
        glDeleteBuffers(1, [self.pbo1])
        if self.dual:
            glDeleteBuffers(1, [self.pbo2])

    ## legacy attribute names (stable API): ytex / utex / vtex
    @property
    def ytex(self):
        return self._tex.get('ytex')

    @property
    def utex(self):
        return self._tex.get('utex')

    @property
    def vtex(self):
        return self._tex.get('vtex')


class GLBridgeNV12(_GLBridgeBase):
    TEX_SPECS = (_GLTex('ytex', 0, GL_RED, 1, 1, 'stride', 'cum'),
                 _GLTex('utex', 1, GL_RG, 0, 0, 'stride//uv_scale', 'merged_uv'))
    FRAGMENT = FRAG_NV12
    NPLANES = (1, 2)

    def __init__(self, player, player_texture, px_format='nv12', dual=False):
        self.uv_scale = 2 if px_format == 'nv12' else 1   ## 1 for nv24, per-axis for nv16
        super().__init__(player, player_texture, px_format, dual)


class GLBridgeYUV420(_GLBridgeBase):
    TEX_SPECS = (_GLTex('ytex', 0, GL_RED, 1, 1, 'stride', 'cum'),
                 _GLTex('utex', 1, GL_RED, 0, 0, 'stride', 'cum'),
                 _GLTex('vtex', 2, GL_RED, 0, 0, 'stride', 'cum'))
    FRAGMENT = FRAG_YUV420
    NPLANES = (3,)

    def __init__(self, player, player_texture, px_format='yuv420', dual=False):
        self.uv_scale = 2 if px_format != 'yuv444' else 1   ## 1 for rgb_planar
        super().__init__(player, player_texture, px_format, dual)


class GLBridgeRGB:
    """Single packed rgb plane -> direct upload into player_texture (no shader)."""
    def __init__(self, player, player_texture, dual=False):
        ## pycuda/gl init requires a valid gl context!
        if CUDA_API == 'PYCUDA':
            import pycuda.autoinit
            import pycuda.gl.autoinit

        self.player = player
        self.player_texture = player_texture
        self.pbosize = self.player.width * self.player.height * 3
        self.dual = dual
        self.mkbuffers()
        if self.dual:
            self.pbos = itertools.cycle([self.pbo1, self.pbo2])
        else:
            self.pbos = itertools.cycle([self.pbo1])
        self.brightness = 0.0   ## fake, unused brightness for API compatibility
        self.contrast = 1.0     ## fake, unused contrast for API compatibility
        self.numplanes = -1
        self._released = False

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def release(self):
        if self._released:
            return
        self._released = True
        glDeleteBuffers(1, [self.pbo1])
        if self.dual:
            glDeleteBuffers(1, [self.pbo2])

    def mkbuffers(self):
        self.pbosize = 3 * self.player.width * self.player.height
        self.pbo1 = _mk_pbo(self.pbosize, GL_STREAM_DRAW)
        if self.dual:
            self.pbo2 = _mk_pbo(self.pbosize, GL_STREAM_DRAW)

    def blit(self, unit=GL_TEXTURE0):
        self.numplanes = len(self.player.planes)
        if self.numplanes != 1:
            raise ValueError(f"GLBridgeRGB expects a single rgb plane, got {self.numplanes}")
        info = __gl_unpack__(self.player.planes[0])
        itemsize = np.dtype(info.typestr).itemsize if info.typestr else 1
        dst_stride = info.width * info.components * itemsize   ## tight row, in bytes
        self.pbosize = dst_stride * info.height
        pbo_ = next(self.pbos)
        ## orphaning buffer is often cheaper!
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, self.pbosize, c_void_p(0), GL_STREAM_DRAW)

        dlpack_to_pbo(info, pbo_, 0, dst_stride=dst_stride)
        ## pbo_ is still bound from above — no need to bind again

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.player_texture)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                        self.player.width,
                        self.player.height,
                        GL_RGB, GL_UNSIGNED_BYTE, c_void_p(0))
        glBindTexture(GL_TEXTURE_2D, 0)          ## unbind player_texture

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)


class GLBridgeOneshot:
    ## one shot blitter for still images
    def __init__(self, player, player_texture):
        self.player = player
        self.player_texture = player_texture
        self.fired = False   ## first blit() must fire; blit() sets it True afterwards
        self.brightness = 0.0
        self.contrast = 1.0
        self._released = False

    def release(self):
        pass

    def blit(self, unit=GL_TEXTURE0):
        if self.fired:
            return
        rgb = self.player.rgb
        glActiveTexture(unit)
        glBindTexture(GL_TEXTURE_2D, self.player_texture)
        ## handle padded numpy rows (bytes_per_px = itemsize*3 for GL_RGB)
        glPixelStorei(GL_UNPACK_ROW_LENGTH, rgb.strides[0] // (rgb.dtype.itemsize * 3))
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                        rgb.shape[1], rgb.shape[0],     ## source of truth: the array itself
                        GL_RGB, GL_UNSIGNED_BYTE,
                        rgb.ctypes.data_as(POINTER(c_byte))  ## no tobytes(): no copy
                        )
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0)
        glBindTexture(GL_TEXTURE_2D, 0)
        self.fired = True


class GLBridge:
    ## auto-detecting facade: the path is chosen at the first blit(), based
    ## on the actual plane layout, then delegates to a dedicated bridge.
    ## pass px_format to force a path and skip detection.
    ## NOTE: _mk_impl dispatches to THIS module's classes (module-local
    ## registry), never to pyglvideo.glbridge's.
    def __init__(self, player, player_texture, px_format=None, dual=False):
        self.player = player
        self.player_texture = player_texture
        self.px_format = px_format   ## 'rgb' | 'nv12' | 'yuv420' | None (auto)
        self.dual = dual
        self.impl = None             ## created at first blit
        self._contrast = 1.0         ## backing fields; property setters forward to impl
        self._brightness = 0.0
        self.numplanes = -1

    @property
    def contrast(self):
        return self._contrast

    @contrast.setter
    def contrast(self, v):
        self._contrast = v
        if self.impl is not None:
            self.impl.contrast = v

    @property
    def brightness(self):
        return self._brightness

    @brightness.setter
    def brightness(self, v):
        self._brightness = v
        if self.impl is not None:
            self.impl.brightness = v

    ## ---- detection ----
    def _detect(self, planes):
        n = len(planes)
        if n == 2:
            return 'nv12'                      ## av nv12: (y, uv)
        if n == 3:
            return 'yuv420'                    ## yuv420p: (y, u, v)
        if n == 1:
            info = __gl_unpack__(planes[0])
            ref = self.player.width * self.player.height   ## frame size in pixels
            tight = info.width * info.height * info.components  ## logical size, stride/padding excluded
            if info.components >= 3 or tight >= 2.5 * ref:
                return 'rgb'                   ## 3-D (h,w,3) plane OR packed 2-D (h,3w)
            if tight <= 1.75 * ref:
                return 'nv12'                  ## merged y+uv plane (~1.5x) or y-only
            raise ValueError(f'cannot infer pixel format: 1 plane, '
                             f'{tight} bytes for a {ref}-pixel frame')
        raise ValueError(f'cannot infer pixel format from {n} planes')

    def _mk_impl(self, path):
        if path == 'rgb':
            return GLBridgeRGB(self.player, self.player_texture, dual=self.dual)
        if path == 'nv12':
            return GLBridgeNV12(self.player, self.player_texture, px_format='nv12', dual=self.dual)
        if path == 'yuv420':
            return GLBridgeYUV420(self.player, self.player_texture, px_format='yuv420', dual=self.dual)
        raise ValueError(f'unsupported pixel format {path!r}')

    ## ---- delegation (stable interface: blit / release / properties) ----
    def blit(self, unit=GL_TEXTURE0):
        if self.impl is None:
            path = self.px_format or self._detect(self.player.planes)
            self.impl = self._mk_impl(path)
            self.impl.contrast = self._contrast      ## seed the new impl once
            self.impl.brightness = self._brightness
        self.impl.blit(unit)
        self.numplanes = self.impl.numplanes

    @property
    def path(self):
        return type(self.impl).__name__ if self.impl else None

    def release(self):
        if self.impl is not None:
            self.impl.release()
            self.impl = None     ## a later blit() re-creates a fresh impl instead of reusing deleted GL objects

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass
