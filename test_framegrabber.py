import os, pathlib
#in vscode, the environment variable can be set through .env file
os.environ["TEST_VIDEO_FILE"]="/home/yves/devel/python/assets/videos/flat/windsurf_stamped.mkv"
if not "TEST_VIDEO_FILE" in os.environ:
    print("You must define TEST_VIDEO_FILE environment variable to point to a video file for testing. ")
    exit()
assert(pathlib.Path(os.environ["TEST_VIDEO_FILE"]).exists())

os.environ["IMGUI_IMPL"]="BUNDLE"
import OpenGL
OpenGL.ERROR_ON_COPY = True
from OpenGL.GL import *
import time
import numpy as np
import sounddevice as sd
import queue
import fractions
import moderngl_window as mglw
if os.environ["IMGUI_IMPL"]!="BUNDLE":
    import imgui
    from moderngl_window.integrations.imgui import ModernglWindowRenderer
    ImTextureRef=lambda x:x
    Vec2=lambda x,y:[x,y]
    get_content_region_avail=lambda:imgui.get_content_region_available()
    naked_window_flags=imgui.WINDOW_NO_SCROLLBAR|imgui.WINDOW_NO_COLLAPSE
    text_input_flags=imgui.INPUT_TEXT_ENTER_RETURNS_TRUE
    BUNDLEAPI='bundle' in str(imgui)
else:
    from imgui_bundle import imgui
    from moderngl_window_integrations_imgui_bundle import ModernglWindowRenderer
    ImTextureRef=lambda x:imgui.ImTextureRef(x)
    Vec2=lambda x,y: (imgui.ImVec2(x,y),)
    get_content_region_avail=lambda:imgui.get_content_region_avail()
    naked_window_flags=imgui.WindowFlags_.no_scrollbar|imgui.WindowFlags_.no_collapse
    text_input_flags=imgui.InputTextFlags_.enter_returns_true
    vec2=lambda x,y:imgui.ImVec2(x,y)
    BUNDLEAPI='bundle' in str(imgui)

from pyglvideo import FrameGrabber,VideoFrameGrabber,AudioFrameGrabber
from pyglvideo import FrameRecorder
from pyglvideo import avopt2valiopt
from pyglvideo.experimental import (GLBridgeYUV420,   # for gpu->(cpu)->gl->yuv_2_rgb
                     GLBridgeNV12,     # for gpu->(cpu)->gl->nv12_2_rgb
                     GLBridgeRGB,      # for gpu->(cpu)->gl
                     CudaBridgeNV12,   # for gl->y+uv->cuda/cpu->__dlpack__
                     CudaBridgeRGB,    # for gl->cuda/cpu->__dlpack__
                     GLBridge          ## pixel format agnostic
                     )

def merge(d1: dict, d2: dict) -> dict:
  result = d1 | d2
  for key, value in result.items():
    if isinstance(value, dict) and isinstance(d1.get(key), dict):
      result[key] = merge(d1[key], value)
  return result

## notes
## GLBridgeYUV420 handles both yuv420 and yuv444. could be easily adapted to any planar format (rgb_planar)
## GLBridgeNV12   handles both nv12 and nv24 (not tested). could be easily adapted for nv16
## RGB            handles interleaved rgb. no shader, no brightness / contrast adjustment

## about pixel formats:
## AV backend
## - hw_accel='cuda' & 'is_hw_owned'=True  => 2 gpu buffers(y+uv)
## - hw_accel='cuda' & 'is_hw_owned'=False => 2 cpu buffers(y+uv)
## - hw_accel=None or options={}           => 3 cpu buffers (y+u+v)
## VALI backend
## - tgt_format='nv12' & is_hw_owned=True    => 1 gpu buffer (y+uv, height=img_height*3/2)
## - tgt_format='nv12' & is_hw_owned=False   => 2 cpu buffer (y+uv)
## - tgt_format='yuv420' & is_hw_owned=True  => 3 gpu buffer (y+uv)
## - tgt_format='yuv420' & is_hw_owned=False => 3 cpu buffer (y+uv)
## - tgt_format='rgb' & is_hw_owned=True     => 1 gpu buffer (rgb)
## - tgt_format='rgb' & is_hw_owned=False    => 1 cpu buffer (rgb)
## define allowed / working profiles
## decode profiles
av_nvdec_gpu2gl_nv12      = {'hwaccel':'cuda', 'is_hw_owned':True,  'tgt_format':None} ## nvdec->gl ;av outputs y and uv planes (nv12) but frame.__dlpack__() outputs 1 merged (h*3//2, w) single-tensor/plane
av_nvdec_cpu2gl_nv12      = {'hwaccel':'cuda', 'is_hw_owned':False, 'tgt_format':None} ## nvdec->cpu->gl; av outputs y and uv planes (nv12)
av_swdec_cpu2gl_yuv420p   = {'hwaccel':None, 'is_hw_owned':False, 'tgt_format':None}   ## cpudec->gl;     av outputs y, u and v planes (yuv420p)
vali_nvdec_gpu2gl_rgb     = {'is_hw_owned':True, 'tgt_format':'rgb'}             ## nvdec->rgb->gl
vali_nvdec_gpu2gl_nv12    = {'is_hw_owned':True, 'tgt_format':'nv12'}            ## nvdec->nv12->gl ; merged y+uv plane (padded stride) — was "crashes", actually a _detect heuristic bug (fixed)
vali_nvdec_gpu2gl_yuv420p = {'is_hw_owned':True, 'tgt_format':'yuv420p'}         ## nvdec->yuv420p->gl
vali_nvdec_cpu2gl_rgb     = {'is_hw_owned':False, 'tgt_format':'rgb'}        ## nvdec->rgb->gl
vali_nvdec_cpu2gl_nv12    = {'is_hw_owned':False, 'tgt_format':'nv12'}       ## nvdec->nv12->gl

##encode profiles
av_h264_nvenc_gl2gpu_nv12={'codec':'h264_nvenc','glconvert':True, 'is_hw_owned':True, 'options':{'pixel_format':'nv12'}   } ## rgb(gl)->y+uv(gl)->nvenc(h264)
av_h264_nvenc_gl2cpu_rgb={'codec':'h264_nvenc','glconvert':False,'is_hw_owned':False,'options':{'pixel_format':'yuv420p'}} ## rgb(gl)->rgb(cpu)->nvenc(h264)
av_h264_swenc_gl2cpu_rgb      ={'codec':'h264',      'glconvert':False,'is_hw_owned':False,'options':{'pixel_format':'yuv420p'}} ## rgb(gl)->rgb(cpu)->swenc(h264)
av_hevc_nvenc_gl2gpu_nv12={'codec':'hevc_nvenc','glconvert':True, 'is_hw_owned':True, 'options':{'pixel_format':'nv12'}   } ## rgb(gl)->y+uv(gl)->nvenc(hevc)

vali_h264_nvenc_gl2gpu_nv12={'codec':'h264','device':0,'glconvert':True,'is_hw_owned':True} ## rgb(gl)->y+uv(gl cuda)->merged nv12->nvenc(h264)
vali_h264_nvenc_gl2gpu_rgb={'codec':'h264','device':0,'glconvert':False,'is_hw_owned':True}
vali_h264_nvenc_gl2cpu_rgb={'codec':'h264','device':0,'glconvert':False,'is_hw_owned':True}

## canonical encoder options, written ONCE in AV/ffmpeg naming.
## AV backend uses them as-is; VALI backend gets avopt2valiopt() of the same dict
## (tune->tuning_info, g->gop, preset p4->P4, pixel_format/crf dropped).
enc_options = { 'preset':'p4',      ## NVENC preset (ffmpeg nvenc: p1..p7)
                    'tune':'hq',        ## ffmpeg -tune hq  -> VALI tuning_info=high_quality
                    'profile':'main',   ## hevc: main|main10|rext ; h264: main|high|high444p
                    'bitrate':'10M',    ## SI suffix; FrameRecorderAV parses it, VALI passes through
                    'g':'30' }          ## ffmpeg -g  -> VALI gop

settings={ 'dec':{ 'av':  av_nvdec_gpu2gl_nv12,
                   'vali':vali_nvdec_gpu2gl_yuv420p,
                   'pil':{},
                 },
           'enc':{ 'av':   merge({'fps':29.97, 'device':0, 'options':enc_options},
                                av_hevc_nvenc_gl2gpu_nv12),
                   'vali': merge({'fps':29.97, 'device':0, 'options':avopt2valiopt(enc_options)},
                                vali_h264_nvenc_gl2gpu_nv12)
                }}  
BACKEND='av'
TEST_RECORDING=True

class FPSCounter:
    def __init__(self,interval):
        self.interval=interval
        self.frame_count=0
        self.seconds=time.time_ns()/1e9
        self._fps=0
    
    def fps(self):
        self.frame_count+=1
        if (self.seconds+self.interval)<time.time_ns()/1e9:
            self._fps=self.frame_count/self.interval
            self.frame_count=0
            self.seconds=time.time_ns()/1e9
        return self._fps

class VideoController:
    """simple controller. controls only one stream (video, but may work with audio?)
    """
    def __init__(self,grabber):
        self.play_t0=-1
        self.grabber=grabber
        self.speed=1
        self.status=0
        ## sinks — wire from the app; all optional
        self.on_pause = None       ## callable(): e.g. player.flush
        self.on_play = None        ## callable(): e.g. re-prime

    def __getattr__(self, attr):
        return getattr(self.grabber, attr)
    
    def play(self):
        self.status=1
        self.play_t0=time.perf_counter()
        if self.on_play: self.on_play()
        self.play_t0=time.perf_counter()
        self.play_anchor=self.grabber.movieposition

    def pause(self):
        self.status=0
        self.play_t0=0

    def toggle(self):
        self.pause() if self.status else self.play()

    def load(self,filename):
        self.grabber.load(filename)
        self.frame_delta=1/self.grabber.frames_per_sec

    def getframe(self, force=False):
        if force or (self.status==1 and time.perf_counter()>self.play_t0+float(self.frame_delta)/self.speed):
            self.grabber.readframe()
            self.play_t0=time.perf_counter()
            return True
        return False
    
    def seek(self,pos=None, frame=None,exact_frame=True,**kwargs):
        ## seeking by frame number is ususally not supported (no known container format support it). 
        ## VALI (with constant frame rate) implement a trick, but recomputes internally the timestamps
        ## in order to be coherent, we rely on finding pts, then seeking
        if not (pos is None):
            self.grabber.seek(pos,exact_frame=True)
        else:
            self.grabber.seek(self.grabber.position_from_index(frame),exact_frame=True)

class AudioVideoController:
    def __init__(self, videograbber, audiograbber=None):
        self.grabber=videograbber
        self.audiograbber=audiograbber     ## set explicitly: __getattr__ would delegate to video
        self.play_t0=-1
        self._last_ticks=-1
        self.speed=1
        self.status=0
        self.chunk=None                     ## audio samples covering the current frame
        ## sinks — wire from the app; all optional
        self.on_chunk = None       ## callable(ndarray): audio players, recorders...
        self.on_pause = None       ## callable(): e.g. player.flush
        self.on_play = None        ## callable(): e.g. re-prime


    def __getattr__(self, attr):
        return getattr(self.grabber, attr)

    def load(self,filename):
        self.grabber.load(filename)
        self.frame_delta = 1/self.grabber.frames_per_sec
        if self.audiograbber is not None:
            try:
                self.audiograbber.load(filename)       ## same file as the video
                self.audiograbber.sync_origin(self.grabber)
            except ValueError as e:
                print(f"audio disabled: {e}")          ## or logger.warning
                self.audiograbber = None               ## video-only mode

    def play(self):
        self.status=1
        if self.audiograbber is not None:
            if self.grabber is not None:
                self.audiograbber.seek(self.grabber.movieposition)   ## re-anchor (video timeline)
            for _ in range(4):                                       ## prime the lead
                self._emit_chunk()
        if self.on_play: self.on_play()
        self.play_t0=time.perf_counter()
        self.play_anchor=self.grabber.movieposition

    def _emit_chunk(self):
        if self.audiograbber is None:
            return
        chunk = self.audiograbber.read_until(
            self.audiograbber.movieposition + self.frame_delta)
        if chunk is not None and self.on_chunk:
            self.on_chunk(chunk)

    def pause(self):
        self.status=0
        self.play_t0=0
        if self.on_pause: self.on_pause()

    def toggle(self):
        self.pause() if self.status else self.play()

    def getframe(self, force=False):
        """Advance one video frame; pulls the matching audio chunk into
        ``self.chunk``. Returns True if a new frame is available."""
        if force or (self.status==1 and time.perf_counter()>self._last_ticks+float(self.frame_delta)/self.speed):
            if self.grabber.readframe():
                self._last_ticks=time.perf_counter()
                if self.audiograbber is not None:
                    p=self.grabber.movieposition
                    self.chunk=self.audiograbber.read_until(p+self.frame_delta)
                return True
        return False

    def seek(self, pos=None, frame=None, exact_frame=True, audio=True):
        if pos is None:
            pos=self.grabber.position_from_index(frame)
        self.grabber.seek(pos, exact_frame=True)
        if self.audiograbber is not None:
            if audio:
                ## a real jump: re-anchor the audio track
                self.audiograbber.seek(pos)
                self.chunk=self.audiograbber.read_until(pos+self.frame_delta)
            else:
                # sequential advance (metronome): NO container seek —
                ## read up to the WALL-CLOCK target passed in `pos`
                ## (cliptime = play_anchor + elapsed), not own_pos+delta
                self.chunk=self.audiograbber.read_until(pos)
            if self.chunk is not None and self.on_chunk:
                self.on_chunk(self.chunk)
        return self.chunk

class AudioPlayer:
    """Push-based soundcard output: plays exactly what is pushed, so
    pause/seek behavior is entirely the controller's."""
    def __init__(self, rate=48000, channels=2):
        self.q = queue.Queue()
        self._rate=rate
        self._leftover = np.zeros((0, channels), np.int16)
        self.stream = sd.OutputStream(samplerate=rate, channels=channels,
                                       dtype='int16', callback=self._cb)
        self.stream.start()
        self._pushed = 0

    def push(self, chunk):
        """Queue one chunk of interleaved int16 samples (or None = skip)."""
        if chunk is not None and len(chunk):
            self._pushed += len(chunk)
            self.q.put(chunk)

    def flush(self):
        """Drop everything queued (call on seek)."""
        self._leftover = np.zeros((0, self.stream.channels), np.int16)
        with self.q.mutex: self.q.queue.clear()

    def _cb(self, outdata, frames, time_info, status):
        need = frames
        while need > 0:
            take = min(need, len(self._leftover))
            if take:
                outdata[frames-need:frames-need+take] = self._leftover[:take]
                self._leftover = self._leftover[take:]
                need -= take
            if not need:
                break
            try:
                self._leftover = self.q.get_nowait()
            except queue.Empty:
                outdata[frames-need:] = 0        ## underrun (paused/seeking) -> silence
                break

    def pending(self):
        """Frames queued but not yet played (leftover + waiting chunks)."""
        n = len(self._leftover)
        with self.q.mutex:
            n += sum(len(c) for c in self.q.queue)
        return n
    
    def close(self):
        self.stream.stop(); self.stream.close()

    def test_tone(self,freq=440, duration=5, chunk_sz_ms=33):
        """Push a synthetic sine tone (self-test; bypasses the grabber)."""
        n = round(self._rate * chunk_sz_ms / 1000)          # frames per chunk
        t = np.arange(self._rate * duration) / self._rate   # keep freq param!
        sine = (np.sin(2 * np.pi * freq * t) * 12000).astype(np.int16)
        for i in range(0, len(sine), n):
            block = sine[i:i+n]
            data = np.column_stack((block, block))           # (n, 2) stereo
            self.push(data)

def is_number(n):
    try:
        float(n)
    except ValueError:
        return False
    return True

class Clock:
    def __init__(self):
        self.t0=time.perf_counter()
    def elapsed(self):
        return time.perf_counter()-self.t0
    def reset(self):
        self.t0=time.perf_counter()

class WindowEvents(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "imgui Integration"
    resource_dir = (pathlib.Path(__file__)).parent.resolve()
    aspect_ratio = None
    vsync=False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        imgui.create_context()
        self.wnd.ctx.error
        self.imgui = ModernglWindowRenderer(self.wnd)

        ## we create an fbo that we will display later using imgui.image()
        self.fbo_width,self.fbo_height=854,int(854/16*9) ## 16:9 aspect ratio
        self.fbo = self.ctx.framebuffer(color_attachments=self.ctx.texture((self.fbo_width,self.fbo_height), 3))
        self.imgui.register_texture(self.fbo.color_attachments[0])
        self.program = self.load_program(path=pathlib.Path(__file__).parent/'flat.glsl')

        ## create buffers
        vertices=np.array([[0.0,0.0], [1.0,0.0], [1.0,1.0], [0.0,1.0]],dtype='<f4')*2-1 ## scale to -1,1
        uv=np.array([[0.0,0.0], [1.0,0.0], [1.0,1.0], [0.0,1.0]],dtype='<f4')
        faces=np.array([0,1,2 ,0,2,3 ],dtype='<i2')
        self.vbo = self.ctx.buffer(np.hstack((vertices,uv)).flatten() )
        self.ibo = self.ctx.buffer(faces)
        self.vao = self.ctx.vertex_array(self.program, 
                                        self.vbo, 'a_position', 'a_uv',
                                        index_buffer=self.ibo,
                                        index_element_size=2)
        
        srcfile=os.environ["TEST_VIDEO_FILE"]
        self.loadfile(srcfile,backend=BACKEND)
        self.imgui.register_texture(self.player_texture)
        self.recorder=None
        self.recording=False
        self.fpscounter=FPSCounter(1)
        self.player.speed=1

        self.cliptime=0
        self.last_ticks=-1

        ## AV|VALIFrameEncoder do not fetch data from opengl directly,
        ## one need to pass them videoplanes in the following format:
        ## av: 
        ## - putframe((rgb,)) (rgb being cpu only)
        ## - putframe((y,uv)) (y & uv being cpu or gpu)
        ## vali:
        ## - putframe((rgb,)) (rgb being cpu or gpu) - vali takes care of convertion
        ## - putframe((y,uv)) ((y,uv) being on gpu, maybe cpu)
        ## obviously, some combinations may not work (eg sending y+uv(gpu) when encoder is not hw)
        ## all combinations have not been tested!
        if TEST_RECORDING and settings["enc"][BACKEND]['glconvert']:
            self.glbridge=CudaBridgeNV12(self.fbo.color_attachments[0].glo,
                                        self.fbo_width,self.fbo_height,
                                        target='cuda' if settings['enc'][BACKEND]['is_hw_owned'] else 'cpu'
                                        )
            ## for debugging rgb2nv12, make sure that we can display the textures in imgui
            self.ytex=self.ctx.external_texture(self.glbridge.ytex,
                                            (self.glbridge.width,self.glbridge.height),
                                            1,0,
                                            'f1')
            self.imgui.register_texture(self.ytex)
            self.uvtex=self.ctx.external_texture(self.glbridge.uvtex,
                                            (self.glbridge.width,self.glbridge.height),
                                            2,0,
                                            'f1')
            self.imgui.register_texture(self.uvtex)
        elif TEST_RECORDING:
            self.glbridge=CudaBridgeRGB(self.fbo.color_attachments[0].glo,
                                        self.fbo_width,self.fbo_height,
                                        target='cuda' if settings['enc'][BACKEND]['is_hw_owned'] else 'cpu'
                                        )

        self.audioplayer=AudioPlayer()
        self.clock=Clock()

    def loadfile(self,srcfile,backend='av',width=None,height=None):
        if pathlib.Path(srcfile).suffix.lower() in ['.jpg','.png']:
            backend='pil'
        ## perform some cleanup - not really required for demo
        try:
            self.bridge.release()
            del self.player
            del self.player_texture
            del self.bridge
        except:
            pass

        _want_audio=True
        if _want_audio:
            self.player=AudioVideoController(FrameGrabber(backend=backend,**settings['dec'][BACKEND]),
                                            AudioFrameGrabber())
            #self.player.on_chunk = lambda chunk:self.audioplayer.push(chunk)
            #self.player.on_pause = lambda:self.audioplayer.flush()
        else:
            self.player=VideoController(FrameGrabber(backend=backend,**settings['dec'][BACKEND]))

        self.player.load(srcfile)
        self.player_texture=self.ctx.texture((self.player.width,self.player.height),3,None)
        self.bridge=GLBridge(self.player.grabber,self.player_texture.glo)
        self.player.status=2
        self.player.getframe()
        self.bridge.blit()
        self.player.status=0
        self.player.toggle()

    def on_render(self, time: float, frametime: float):
        self.wnd.use()
        self.render_ui()
    
    def render_ui(self):
        imgui.new_frame()
        imgui.begin("Controls")
        imgui.text("FPS : "+str(self.fpscounter._fps))
        seek,seekto_s=imgui.input_text("Jump to time",f"{self.player.grabber.movieposition}",flags=text_input_flags)
        if seek and is_number(seekto_s):
            self.player.seek(pos=float(seekto_s))
            self.bridge.blit()
        seek,seekto_f=imgui.input_text("Jump to frame",f"{int(self.player.grabber.movieidx)}",flags=text_input_flags)
        if seek and is_number(seekto_f):
            self.player.seek(frame=int(seekto_f))
            self.bridge.blit()
        seek,seekto_p=imgui.input_text("Jump to pts",f"{int(self.player.grabber.frame_info.pts)}",flags=text_input_flags)
        changed, self.recording=imgui.checkbox("Record output",self.recording)
        if changed:
            if self.recording:
                self.recorder=FrameRecorder(f"../output_{self.player.backend}.mp4",
                                            self.fbo_width,self.fbo_height,
                                            backend=self.player.backend,
                                            codec=settings['enc'][BACKEND]['codec'],
                                            options=settings['enc'][BACKEND]['options'])
            else:
                self.recorder.close()
                self.recorder=None
        if imgui.button("Pause" if self.player.status else "Play"):
            self.player.toggle()
            print("pending samples:", self.audioplayer.pending())
        if imgui.button("step"):
            self.player.getframe(force=True)
            self.bridge.blit()
        changed,self.player.speed=imgui.input_float("Speed", self.player.speed)
        imgui.separator
        imgui.text(f"Stream:")
        imgui.text(f" - duration  : {self.player.grabber.movieduration}")
        imgui.text(f" - timebase  : {self.player.grabber.frames_per_sec.numerator}")
        imgui.text(f" - fps       : {self.player.grabber.frames_per_sec.numerator}/{self.player.grabber.frames_per_sec.denominator}")
        imgui.text(f" - first pts : {self.player.grabber.first_pts}")
        imgui.text(f"Frame:")
        imgui.text(f" - timebase  : {self.player.grabber.frame_info.time_base.denominator}")
        imgui.text(f" - pts       : {self.player.grabber.frame_info.pts}")
        imgui.text(f" - index     : {self.player.grabber.movieidx}")
        imgui.text(f" - time      : {self.player.grabber.movieposition}({float(self.player.grabber.movieposition)})")
        imgui.text("BUNDLE API" if BUNDLEAPI else "CLASSIC API")
        imgui.text("Decoder:")
        imgui.text(f" - backend   : {self.player.backend}")
        imgui.text(f" - bridge    : {self.bridge.__class__.__name__}")
        imgui.text(f" - pxformat  : {self.player.grabber.px_format}")
        imgui.text(f" - planes    : {self.bridge.numplanes}")
        imgui.text("Debugging")
        imgui.text(f"player.last_ticks (replay origin) : {self.player.play_t0}")
        imgui.end()
        
        imgui.begin(f"Decoding RGB buffer", flags=naked_window_flags)
        if BUNDLEAPI:
            width=imgui.get_content_region_avail()[0]
            imgui.image(
                        ImTextureRef(self.fbo.color_attachments[0].glo),
                        imgui.ImVec2(width,width*self.fbo_height/self.fbo_width),
                        uv0=imgui.ImVec2(0,0),uv1=imgui.ImVec2(1,1))
        else:
            width=imgui.get_content_region_available()[0]
            imgui.image(self.fbo.color_attachments[0].glo,
                        width,width*self.fbo_height/self.fbo_width,
                        uv0=(0,0),uv1=(1,1))
        imgui.end()
        
        newframe=False
        ## normal way of proceeding
        loop='pull'
        if loop=='pull':
            if self.player.getframe():
                self.bridge.blit()
                if self.player.speed==1.0:
                    self.audioplayer.push(self.player.chunk)
                fps=self.fpscounter.fps()
                newframe=True
        elif loop=='clock':
            ## alternate way using pseudo seek
            ## because "seek" method only seeks when there is a negative or a large positive gap
            ## we can use seek method while keeping the same performance
            if self.player.status==1 and self.clock.elapsed()>self.player.frame_delta/self.player.speed:
                self.clock.reset()
                self.cliptime=self.player.play_anchor+time.perf_counter()-self.player.play_t0
                self.player.seek(self.cliptime, audio=False)
                self.bridge.blit()
                if self.player.speed==1.0:
                    self.audioplayer.push(self.player.chunk)
                fps=self.fpscounter.fps()
                newframe=True

        ##
        # if self.player.status==1:
        #     got_video=self.vplayer.getframe()
        #     got_audio=self.aplayer.getframe()
        #     if got_video:
        #         self.bridge.blit()
        #         ## process video, shaders, etc
        #     if got_audio:
        #         ## process audio, etc
        #     if self.recorder:
        #         if got_video:
        #             self.recorder.putframe(fetch_current_video_frame(),kind='video')
        #         if got_audio:
        #             self.recorder.putframe(fetch_current_audio_frame(),kind='audio')

        ##
        ## FBO RENDERING - the program records the fbo, not the decoded texture nore the screen!
        self.fbo.use()
        self.fbo.clear(0.0,0.0,0.0)
        self.player_texture.use(0)
        self.program['u_tex0']=0
        self.vao.render(6)
        self.wnd.use()
        
        ## theoretically, we only need this if we want the gl to perform rgb->nv12 conversion
        if self.glbridge:
            self.glbridge.blit()
        ##
        if self.glbridge and isinstance(self.glbridge,CudaBridgeNV12):
            imgui.begin("Encoding - uv buffer")
            width=get_content_region_avail()[0]
            imgui.image(ImTextureRef(self.uvtex.glo),
                        *Vec2(width,width*self.glbridge.height/self.glbridge.width),
                        uv0=(0,0),uv1=(1.0,1.0))
            imgui.end()
        ##

        if newframe and self.recorder:
            if self.glbridge:
                self.recorder.putframe(self.glbridge.planes)
               
        imgui.render()
        self.imgui.render(imgui.get_draw_data())

    def on_resize(self, width: int, height: int):
        #self.prog["m_proj"].write(glm.perspective(glm.radians(75), self.wnd.aspect_ratio, 1, 100))
        self.imgui.resize(width, height)

    def on_key_event(self, key, action, modifiers):
        self.imgui.key_event(key, action, modifiers)

    def on_mouse_position_event(self, x, y, dx, dy):
        self.imgui.mouse_position_event(x, y, dx, dy)

    def on_mouse_drag_event(self, x, y, dx, dy):
        self.imgui.mouse_drag_event(x, y, dx, dy)

    def on_mouse_scroll_event(self, x_offset, y_offset):
        self.imgui.mouse_scroll_event(x_offset, y_offset)

    def on_mouse_press_event(self, x, y, button):
        self.imgui.mouse_press_event(x, y, button)

    def on_mouse_release_event(self, x: int, y: int, button: int):
        self.imgui.mouse_release_event(x, y, button)

    def on_unicode_char_entered(self, char):
        self.imgui.unicode_char_entered(char)


if __name__ == "__main__":
    mglw.run_window_config(WindowEvents)
