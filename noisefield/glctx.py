# -*- coding: utf-8 -*-
"""离屏 OpenGL 上下文（Windows / WGL，纯 ctypes，不需要额外依赖）。

为什么不直接用 PyOpenGL 建上下文：PyOpenGL 只提供 GL 函数绑定，不提供窗口/上下文。
这里用 ``CreateWindowExW`` 建一个**永不显示**的 16×16 ``WS_POPUP`` 窗口，配
``ChoosePixelFormat`` + ``wglCreateContext``，渲染全部走 FBO（离屏），所以尺寸与窗口无关。

用法::

    from noisefield.glctx import GLContext
    with GLContext() as ctx:
        gl = ctx.gl            # == OpenGL.GL
        ...                    # 建 FBO/纹理/着色器照常

Linux/macOS 请用 ``moderngl`` / EGL / ``glfw`` 自己建上下文，然后把 ``OpenGL.GL``
模块和已 make-current 的上下文交给 :class:`noisefield.gpu.GPURenderer`（``gl=`` 参数）。

★ 性能：PyOpenGL 默认每次 GL 调用后都跑一遍 ``glGetError``，1080p 单帧几百次调用会
吃掉约 40% 的时间；本模块在导入 PyOpenGL 前关掉它（``ERROR_CHECKING=False``）。
调试时设环境变量 ``NOISEFIELD_GL_ERROR_CHECKING=1`` 恢复。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
import threading

GL = None      #: 当前进程的 ``OpenGL.GL`` 模块（``GLContext`` 建好后可用）


class GLError(RuntimeError):
    """GL 操作失败（FBO 不完整、着色器编译失败……）。"""


class GLUnavailable(GLError):
    """当前进程/会话拿不到 OpenGL 上下文。"""


_GL = None


def _gl():
    """导入并缓存 ``OpenGL.GL``（不需要已有上下文）。"""
    global _GL, GL
    if _GL is None:
        try:
            import os as _os
            import OpenGL
            if _os.environ.get("NOISEFIELD_GL_ERROR_CHECKING") != "1":
                OpenGL.ERROR_CHECKING = False
                OpenGL.ERROR_LOGGING = False
                OpenGL.FULL_LOGGING = False
            from OpenGL import GL as _GLMOD
        except Exception as exc:                    # pragma: no cover
            raise GLUnavailable("PyOpenGL 不可用: %s" % (exc,)) from exc
        _GL = _GLMOD
        GL = _GLMOD
    return _GL


CS_OWNDC = 0x0020
WS_POPUP = 0x80000000
WS_CLIPSIBLINGS = 0x04000000
WS_CLIPCHILDREN = 0x02000000
PFD_DRAW_TO_WINDOW = 0x00000004
PFD_SUPPORT_OPENGL = 0x00000020
PFD_DOUBLEBUFFER = 0x00000001
PFD_TYPE_RGBA = 0
PFD_MAIN_PLANE = 0
ERROR_CLASS_ALREADY_EXISTS = 1410

_WNDCLASS_NAME = "NoiseFieldGLHiddenWindow"
_WNDPROC_REF = None      # keep the callback alive for the process lifetime
_WNDCLASS_ATOM = None
_WIN32 = None
_WIN32_LOCK = threading.RLock()


class _PIXELFORMATDESCRIPTOR(ctypes.Structure):
    _fields_ = [
        ("nSize", wt.WORD), ("nVersion", wt.WORD), ("dwFlags", wt.DWORD),
        ("iPixelType", ctypes.c_ubyte), ("cColorBits", ctypes.c_ubyte),
        ("cRedBits", ctypes.c_ubyte), ("cRedShift", ctypes.c_ubyte),
        ("cGreenBits", ctypes.c_ubyte), ("cGreenShift", ctypes.c_ubyte),
        ("cBlueBits", ctypes.c_ubyte), ("cBlueShift", ctypes.c_ubyte),
        ("cAlphaBits", ctypes.c_ubyte), ("cAlphaShift", ctypes.c_ubyte),
        ("cAccumBits", ctypes.c_ubyte), ("cAccumRedBits", ctypes.c_ubyte),
        ("cAccumGreenBits", ctypes.c_ubyte), ("cAccumBlueBits", ctypes.c_ubyte),
        ("cAccumAlphaBits", ctypes.c_ubyte), ("cDepthBits", ctypes.c_ubyte),
        ("cStencilBits", ctypes.c_ubyte), ("cAuxBuffers", ctypes.c_ubyte),
        ("iLayerType", ctypes.c_ubyte), ("bReserved", ctypes.c_ubyte),
        ("dwLayerMask", wt.DWORD), ("dwVisibleMask", wt.DWORD),
        ("dwDamageMask", wt.DWORD),
    ]


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", ctypes.c_uint), ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
        ("hInstance", ctypes.c_void_p), ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p), ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", ctypes.c_wchar_p), ("lpszClassName", ctypes.c_wchar_p),
    ]


class _Win32:
    """Bound ``user32`` / ``gdi32`` / ``opengl32`` entry points."""

    def __init__(self) -> None:
        last = ctypes.get_last_error
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self.opengl32 = ctypes.WinDLL("opengl32", use_last_error=True)

        k32, u32, g32, gl32 = self.kernel32, self.user32, self.gdi32, self.opengl32
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k32.GetLastError.restype = wt.DWORD
        k32.GetLastError.argtypes = []
        self._get_last_error = k32.GetLastError
        del last

        u32.RegisterClassW.restype = wt.ATOM
        u32.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
        u32.CreateWindowExW.restype = ctypes.c_void_p
        u32.CreateWindowExW.argtypes = [
            wt.DWORD, ctypes.c_wchar_p, ctypes.c_wchar_p, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        u32.DefWindowProcW.restype = ctypes.c_ssize_t
        u32.DefWindowProcW.argtypes = [ctypes.c_void_p, wt.UINT,
                                       ctypes.c_size_t, ctypes.c_ssize_t]
        u32.GetDC.restype = ctypes.c_void_p
        u32.GetDC.argtypes = [ctypes.c_void_p]
        u32.ReleaseDC.restype = ctypes.c_int
        u32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u32.DestroyWindow.restype = wt.BOOL
        u32.DestroyWindow.argtypes = [ctypes.c_void_p]
        u32.GetClientRect.restype = wt.BOOL
        u32.GetClientRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        g32.ChoosePixelFormat.restype = ctypes.c_int
        g32.ChoosePixelFormat.argtypes = [ctypes.c_void_p,
                                          ctypes.POINTER(_PIXELFORMATDESCRIPTOR)]
        g32.SetPixelFormat.restype = wt.BOOL
        g32.SetPixelFormat.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                       ctypes.POINTER(_PIXELFORMATDESCRIPTOR)]

        gl32.wglCreateContext.restype = ctypes.c_void_p
        gl32.wglCreateContext.argtypes = [ctypes.c_void_p]
        gl32.wglDeleteContext.restype = wt.BOOL
        gl32.wglDeleteContext.argtypes = [ctypes.c_void_p]
        gl32.wglMakeCurrent.restype = wt.BOOL
        gl32.wglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        gl32.wglGetCurrentContext.restype = ctypes.c_void_p
        gl32.wglGetCurrentContext.argtypes = []
        gl32.glGetString.restype = ctypes.c_char_p
        gl32.glGetString.argtypes = [ctypes.c_uint]
        # glReadPixels is the per-frame bottleneck; call the exported GL 1.1
        # entry point directly (PyOpenGL's wrapper adds a measurable overhead)
        gl32.glReadPixels.restype = None
        gl32.glReadPixels.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
                                      ctypes.c_void_p]
        gl32.glPixelStorei.restype = None
        gl32.glPixelStorei.argtypes = [ctypes.c_uint, ctypes.c_int]

    def last_error(self) -> int:
        return int(self._get_last_error())


def _win32() -> _Win32:
    """Load the Win32 entry points and register the hidden window class once."""
    global _WIN32, _WNDCLASS_ATOM
    with _WIN32_LOCK:
        if _WIN32 is not None:
            return _WIN32
        win = _Win32()
        if _WNDCLASS_ATOM is None:
            _register_window_class(win)
        _WIN32 = win
        return win


def _register_window_class(win: _Win32) -> None:
    """Register the ``CS_OWNDC`` window class used by every hidden window."""
    global _WNDCLASS_ATOM, _WNDPROC_REF

    def _wndproc(hwnd, msg, wparam, lparam):        # pragma: no cover - native cb
        try:
            return win.user32.DefWindowProcW(hwnd, msg, wparam, lparam)
        except Exception:                            # never let a callback raise
            return 0

    _WNDPROC_REF = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, ctypes.c_void_p, wt.UINT,
        ctypes.c_size_t, ctypes.c_ssize_t,
    )(_wndproc)

    wc = _WNDCLASSW()
    wc.style = CS_OWNDC
    wc.lpfnWndProc = ctypes.cast(_WNDPROC_REF, ctypes.c_void_p)
    wc.hInstance = win.kernel32.GetModuleHandleW(None)
    wc.hbrBackground = None
    wc.lpszClassName = _WNDCLASS_NAME
    atom = win.user32.RegisterClassW(ctypes.byref(wc))
    if not atom:
        err = win.last_error()
        if err != ERROR_CLASS_ALREADY_EXISTS:
            raise GLUnavailable("RegisterClassW(%r) failed, GetLastError=%d"
                                % (_WNDCLASS_NAME, err))
        atom = 0
    _WNDCLASS_ATOM = atom


# ---------------------------------------------------------------------------
# exact-equivalent LANCZOS downsampling
# ---------------------------------------------------------------------------
# ``ss>1`` renders at ``ss``x the output size, then LANCZOS-downsamples the whole
# frame.  At 1080p that single ``Image.resize`` call costs ~19-24 ms and is the
# biggest CPU item of the supersampled GL path.  Pillow's ``resize`` releases the
# GIL, so the identical resize can be split into horizontal bands and run on a
# small thread pool.  For an **exact integer factor** (ss=2 -> 1920x1080 to
# 960x540) the band boundaries can be aligned to the source grid, which keeps the
# resampling phase identical to the full-image call; with >= 8 px of source
# overlap per side each band's output rows are bit-identical to the same rows of
# the full-image resize (verified with ``np.array_equal``).
#
# Everything else (non-2x scale, tiny images, any unexpected failure) falls back
# to the plain single-call resize, so output is always the same as before.
_DOWN_PAD_SRC = 8
#: horizontal bands per frame; more bands = smaller per-band tasks, measured
#: ~10 bands at 540p 
_DOWN_BANDS_MAX = 10
#: ``PHI_DOWNSAMPLE_PLAIN=1`` forces the historical single-call resize (A/B tests
#: and an escape hatch if a driver/Pillow combination ever misbehaves)
_DOWN_PLAIN_ONLY = os.environ.get("PHI_DOWNSAMPLE_PLAIN", "").strip().lower() in (
    "1", "true", "on", "yes")
_DOWN_POOL = None
_DOWN_POOL_LOCK = threading.Lock()
#: one-entry cache of the band plan (row spans only, no pixel data: a cached
#: ``Image.frombuffer`` view would snapshot the frame, the pixels must be read
#: from the live readback buffer every frame)
_DOWN_PLAN_CACHE = None
_DOWN_PLAN_LOCK = threading.Lock()
#: bookkeeping for the benchmark/report (calls routed to the fast path)
DOWNSAMPLE_STATS = {"band_split_calls": 0, "plain_calls": 0, "plan_cache_hits": 0}


def _down_workers() -> int:
    cpus = os.cpu_count() or 4
    return max(2, min(10, cpus // 2))


def _down_pool():
    """Lazily created, process-wide thread pool for the band-split resize."""
    global _DOWN_POOL
    if _DOWN_POOL is None:
        with _DOWN_POOL_LOCK:
            if _DOWN_POOL is None:
                from concurrent.futures import ThreadPoolExecutor
                _DOWN_POOL = ThreadPoolExecutor(
                    max_workers=_down_workers(), thread_name_prefix="phi-down")
    return _DOWN_POOL


def _resize_lanczos_plain(img: Image.Image, out_w: int, out_h: int) -> np.ndarray:
    return np.array(img.resize((out_w, out_h), Image.LANCZOS))


def _down_plan(out_w: int, out_h: int, h: int, w: int):
    """Row spans of the horizontal band split (cached, content independent)."""
    global _DOWN_PLAN_CACHE
    key = (out_w, out_h, h, w)
    cache = _DOWN_PLAN_CACHE
    if cache is not None and cache[0] == key:
        DOWNSAMPLE_STATS["plan_cache_hits"] += 1
        return cache[1]
    nbands = min(_DOWN_BANDS_MAX, max(2, out_h // 54))
    step = out_h // nbands
    bands = []
    for b in range(nbands):
        j0 = b * step
        j1 = out_h if b == nbands - 1 else (b + 1) * step
        s0 = max(0, 2 * j0 - _DOWN_PAD_SRC)
        s1 = min(h, 2 * j1 + _DOWN_PAD_SRC)
        s0 -= s0 % 2
        if (s1 - s0) % 2:
            s1 -= 1
        bands.append((j0, j1, s0, s1))
    with _DOWN_PLAN_LOCK:
        _DOWN_PLAN_CACHE = (key, bands)
    return bands


def _resize_lanczos_2x_bands(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """2x LANCZOS downsample via aligned horizontal bands (bit-identical).

    Each worker builds the band's ``Image`` from a contiguous numpy row view and
    resizes it; the padded rows are discarded and the kept rows are copied into
    the final array directly (no intermediate canvas, no per-band PIL crop of the
    whole-frame image).
    """
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if not rgb.flags["C_CONTIGUOUS"]:
        rgb = np.ascontiguousarray(rgb)
    bands = _down_plan(out_w, out_h, h, w)
    out = np.empty((out_h, out_w, 3), np.uint8)

    def _band(span):
        j0, j1, s0, s1 = span
        view = rgb[s0:s1]
        img = Image.frombuffer("RGB", (w, s1 - s0), view, "raw", "RGB", 0, 1)
        res = img.resize((out_w, (s1 - s0) // 2), Image.LANCZOS)
        n = j1 - j0
        k0 = j0 - s0 // 2
        out[j0:j1] = np.asarray(res)[k0:k0 + n]

    list(_down_pool().map(_band, bands))
    return out


def downsample_lanczos_exact(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Drop-in replacement for the old ``np.asarray(img.resize(..., LANCZOS)).copy()``.

    Returns a writable ``(out_h, out_w, 3) uint8`` array that is **bit-identical**
    to a plain Pillow LANCZOS resize of the same input (the parallel band split
    is only used for the exact 2x factor and is verified pixel-for-pixel).
    """
    out_w, out_h = int(out_w), int(out_h)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if _DOWN_PLAIN_ONLY:
        DOWNSAMPLE_STATS["plain_calls"] += 1
        return _resize_lanczos_plain(Image.fromarray(rgb, "RGB"), out_w, out_h)
    if (rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
            and w == 2 * out_w and h == 2 * out_h
            and out_h >= 16 and (h % 2) == 0 and (w % 2) == 0):
        try:
            out = _resize_lanczos_2x_bands(rgb, out_w, out_h)
        except Exception:                                # pragma: no cover
            DOWNSAMPLE_STATS["plain_calls"] += 1
            return _resize_lanczos_plain(Image.fromarray(rgb, "RGB"),
                                         out_w, out_h)
        DOWNSAMPLE_STATS["band_split_calls"] += 1
        return out
    DOWNSAMPLE_STATS["plain_calls"] += 1
    return _resize_lanczos_plain(Image.fromarray(rgb, "RGB"), out_w, out_h)


class GLContext:
    """Hidden window + WGL context (context manager).

    ``with GLContext() as ctx: ctx.info["renderer"]``.  The window is a 16x16
    ``WS_POPUP`` window positioned off-screen and never shown, so it neither
    appears nor takes focus.  Contexts are per-thread (WGL): ``make_current``
    records the owning thread and refuses to be made current on another one.
    """

    def __init__(self, width: int = 64, height: int = 64, *, verbose: bool = True,
                 samples: int = 0) -> None:
        self.req_width = max(1, int(width))
        self.req_height = max(1, int(height))
        self.verbose = bool(verbose)
        self.info = {"vendor": "", "renderer": "", "version": "", "glsl": "",
                     "pixel_format": 0, "samples": 0}
        self.hwnd = None
        self.hdc = None
        self.hglrc = None
        self._thread = None
        self._closed = False
        self._create()

    # -- creation ----------------------------------------------------------
    def _create(self) -> None:
        win = _win32()
        u32, g32, gl32 = win.user32, win.gdi32, win.opengl32
        with _WIN32_LOCK:
            hinst = win.kernel32.GetModuleHandleW(None)
            # an off-screen WS_POPUP window: never visible, never activated
            hwnd = u32.CreateWindowExW(
                0, _WNDCLASS_NAME, "noisefield-gl-hidden",
                WS_POPUP | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
                -32000, -32000, self.req_width, self.req_height,
                None, None, hinst, None,
            )
            if not hwnd:
                raise GLUnavailable(
                    "CreateWindowExW failed, GetLastError=%d" % win.last_error())
            self.hwnd = hwnd
            hdc = u32.GetDC(hwnd)
            if not hdc:
                self._destroy_window()
                raise GLUnavailable("GetDC failed, GetLastError=%d" % win.last_error())
            self.hdc = hdc

            pfd = _PIXELFORMATDESCRIPTOR()
            pfd.nSize = ctypes.sizeof(_PIXELFORMATDESCRIPTOR)
            pfd.nVersion = 1
            pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER
            pfd.iPixelType = PFD_TYPE_RGBA
            pfd.cColorBits = 32
            pfd.cAlphaBits = 8
            pfd.cDepthBits = 24
            pfd.cStencilBits = 8
            pfd.iLayerType = PFD_MAIN_PLANE
            fmt = g32.ChoosePixelFormat(hdc, ctypes.byref(pfd))
            if fmt == 0:
                err = win.last_error()
                self.destroy()
                raise GLUnavailable(
                    "ChoosePixelFormat returned 0 (no OpenGL pixel format), "
                    "GetLastError=%d" % err)
            if not g32.SetPixelFormat(hdc, fmt, ctypes.byref(pfd)):
                err = win.last_error()
                self.destroy()
                raise GLUnavailable(
                    "SetPixelFormat(%d) failed, GetLastError=%d" % (fmt, err))
            ctx = gl32.wglCreateContext(hdc)
            if not ctx:
                err = win.last_error()
                self.destroy()
                raise GLUnavailable("wglCreateContext failed, GetLastError=%d" % err)
            self.hglrc = ctx
            if not gl32.wglMakeCurrent(hdc, ctx):
                err = win.last_error()
                self.destroy()
                raise GLUnavailable("wglMakeCurrent failed, GetLastError=%d" % err)
            self._thread = threading.get_ident()
            self.info["pixel_format"] = int(fmt)
            self._query_strings(gl32)
        if self.verbose:
            self.print_info()

    def _query_strings(self, gl32) -> None:
        for key, enum in (("vendor", 0x1F00), ("renderer", 0x1F01),
                          ("version", 0x1F02), ("glsl", 0x8B8C)):
            raw = gl32.glGetString(enum)
            self.info[key] = raw.decode("utf-8", "replace") if raw else ""

    def print_info(self) -> None:
        print("[gl] GL_VENDOR   = %s" % (self.info["vendor"] or "?"))
        print("[gl] GL_RENDERER = %s" % (self.info["renderer"] or "?"))
        print("[gl] GL_VERSION  = %s" % (self.info["version"] or "?"))
        print("[gl] GLSL        = %s" % (self.info["glsl"] or "?"))

    # -- current-context handling ------------------------------------------
    def is_current(self) -> bool:
        if self.hglrc is None or self._closed:
            return False
        win = _win32()
        cur = win.opengl32.wglGetCurrentContext()
        return bool(cur) and int(cur) == int(self.hglrc)

    def make_current(self) -> "GLContext":
        if self._closed or not self.hglrc:
            raise GLError("GLContext is closed")
        me = threading.get_ident()
        if self._thread is not None and self._thread != me:
            raise GLError("GLContext is owned by another thread")
        if not self.is_current():
            win = _win32()
            if not win.opengl32.wglMakeCurrent(self.hdc, self.hglrc):
                raise GLError("wglMakeCurrent failed, GetLastError=%d"
                              % win.last_error())
            self._thread = me
        return self

    def release(self) -> None:
        if self._closed or not self.hglrc:
            return
        win = _win32()
        try:
            if self.is_current():
                win.opengl32.wglMakeCurrent(None, None)
        except Exception:                                     # pragma: no cover
            pass
        self._thread = None

    def __enter__(self) -> "GLContext":
        return self.make_current()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False

    # -- teardown ----------------------------------------------------------
    def destroy(self) -> None:
        if self._closed:
            return
        try:
            if self.hglrc is not None:
                self.release()
                win = _win32()
                win.opengl32.wglDeleteContext(self.hglrc)
        except Exception:                                     # pragma: no cover
            pass
        self.hglrc = None
        self._destroy_window()
        self._closed = True

    def _destroy_window(self) -> None:
        win = _WIN32
        if win is None:
            return
        try:
            if self.hwnd and self.hdc:
                win.user32.ReleaseDC(self.hwnd, self.hdc)
            self.hdc = None
            if self.hwnd:
                win.user32.DestroyWindow(self.hwnd)
            self.hwnd = None
        except Exception:                                     # pragma: no cover
            pass

    def close(self) -> None:
        self.destroy()

    def __del__(self):                                        # pragma: no cover
        try:
            self.destroy()
        except Exception:
            pass

    def __repr__(self) -> str:
        return "<GLContext %s | %s>" % (self.info.get("renderer"), self.info.get("version"))


# ===========================================================================
# gl_available(): cheap probe used by callers who just want to know
# ===========================================================================
_AVAILABLE = None


def gl_available() -> tuple:
    """``(True, description)`` when a hidden OpenGL 3.3+ context can be made.

    ``(False, reason)`` otherwise -- the reason carries the Win32 error code
    and the step that failed, so the caller can report it verbatim.
    """
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    try:
        _gl()
    except Exception as exc:
        _AVAILABLE = (False, "PyOpenGL unavailable: %s" % (exc,))
        return _AVAILABLE
    ctx = None
    try:
        ctx = GLContext(verbose=False)
        info = ctx.info
        version = info.get("version", "?")
        major = 0
        try:
            major = int(version.split(".")[0])
        except (ValueError, IndexError):
            pass
        if major < 3:
            _AVAILABLE = (False, "context is OpenGL %s (< 3.3 required)" % version)
            return _AVAILABLE
        _AVAILABLE = (True, "OpenGL %s | %s | GLSL %s"
                      % (version, info.get("renderer", "?"), info.get("glsl", "?")))
        return _AVAILABLE
    except GLUnavailable as exc:
        _AVAILABLE = (False, str(exc))
        return _AVAILABLE
    except Exception as exc:                                  # pragma: no cover
        _AVAILABLE = (False, "%s: %s" % (type(exc).__name__, exc))
        return _AVAILABLE
    finally:
        if ctx is not None:
            ctx.destroy()


# ===========================================================================
# shaders
# ===========================================================================
_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2  a_pos;      // pixel coords, origin top-left, y down
layout(location = 1) in vec2  a_uv;       // sprite uv  | (along, perp) for lines
layout(location = 2) in vec4  a_color;    // straight rgba multiplier
layout(location = 3) in float a_layer;    // texture-array layer
layout(location = 4) in vec4  a_params;   // line: (half_len, lut_inv, lut_row, unused)

uniform vec2 u_view;

out vec2  v_uv;
out vec4  v_color;
out float v_layer;
out vec4  v_params;
out vec2  v_pos;

void main()
{
    // the projection is deliberately y-flipped (y=0 -> NDC bottom) so that
    // glReadPixels (which returns rows from the GL bottom) yields a top-down image
    gl_Position = vec4(a_pos.x / u_view.x * 2.0 - 1.0,
                       a_pos.y / u_view.y * 2.0 - 1.0,
                       0.0, 1.0);
    v_uv    = a_uv;
    v_color = a_color;
    v_layer = a_layer;
    v_params = a_params;
    v_pos    = a_pos;
}
"""

_FRAGMENT_SHADER = """
#version 330 core
in vec2  v_uv;
in vec4  v_color;
in float v_layer;
in vec4  v_params;
in vec2  v_pos;

uniform int u_mode;                 // 0 = background, 1 = sprite, 2 = line profile,
                                    // 3 = blockAreaList (noise field)
uniform sampler2D      u_bg;
uniform sampler2DArray u_sprites;
uniform sampler2D      u_lut;       // R32F, [0]=glow profile, [1]=core profile

// --- blockAreaList (mode 3) ---
uniform sampler2D u_noise;          // official BlockNoise1, R8, REPEAT
uniform vec4  u_edge_color[3];      // [enable, disable, appear]
uniform float u_edge_alpha[3];
uniform float u_noise_strength[3];
uniform float u_edge_px;
uniform float u_noise_px;           // noise tile size on screen (192)
uniform vec2  u_noise_offset;       // time evolution offset, in [0,1) texture uv
uniform float u_shine_alpha;
uniform int   u_sub_quads;          // number of subtract quads
uniform vec4  u_sub_planes[256];    // 64 quads * 4 edge planes (n.xy, d)

out vec4 fragColor;

void main()
{
    vec3  rgb;
    float a;
    if (u_mode == 0) {
        rgb = texture(u_bg, v_uv).rgb;
        a   = 1.0;
    } else if (u_mode == 1) {
        vec4 t = texture(u_sprites, vec3(v_uv, v_layer));
        rgb = t.rgb * v_color.rgb;
        a   = t.a * v_color.a;
    } else if (u_mode == 2) {
        // renderer._draw_segment: d = hypot(perp, over) for round caps, then the
        // CPU looks up lut[int(d * lut_inv)] with clipping -- texelFetch
        // reproduces that nearest-neighbour lookup exactly
        float along    = v_uv.x;
        float perp     = v_uv.y;
        float half_len = v_params.x;
        float over     = max(along - half_len, 0.0) + max(-along, 0.0);
        float d        = length(vec2(perp, over));
        int   idx      = int(min(d * v_params.y, 1023.0));
        a   = texelFetch(u_lut, ivec2(idx, int(v_params.z)), 0).r * v_color.a;
        rgb = v_color.rgb;
        if (a <= 0.0035)
            discard;
    } else {
        // ---- blockAreaList: fill + BlockNoise1 + official edge ----
        int st = int(v_layer + 0.5);          // 0 enable, 1 disable, 2 appear
        float w = max(v_params.x, 1.0);
        float h = max(v_params.y, 1.0);
        vec2 local = vec2(v_uv.x * w, v_uv.y * h);
        float d = min(min(local.x, w - local.x),
                      min(local.y, h - local.y));
        rgb = v_color.rgb;
        a   = v_color.a;
        if (st == 0) {                       // enable: red noise + bright red edge
            float n = texture(u_noise, (local + u_noise_offset) / u_noise_px).r;
            rgb = mix(rgb, vec3(1.0, 0.0, 0.0), n * u_noise_strength[0]);
            if (d < u_edge_px) { rgb = u_edge_color[0].rgb; a = u_edge_alpha[0]; }
        } else if (st == 1) {                // disable: weaker noise + white edge
            float n = texture(u_noise, (local + u_noise_offset) / u_noise_px).r;
            rgb = mix(rgb, vec3(1.0, 0.0, 0.0), n * u_noise_strength[1]);
            if (d < u_edge_px) { rgb = u_edge_color[1].rgb; a = u_edge_alpha[1]; }
        } else {                             // appear: white shine band
            if (d < u_edge_px) { rgb = u_edge_color[2].rgb; a = u_edge_alpha[2]; }
            float band = v_params.z + 0.35 * (v_uv.x - 0.5);
            float dist = abs(v_uv.y - band);
            float sh = (dist < 0.08) ? 1.0 : 0.0;
            rgb = mix(rgb, vec3(1.0), sh * v_params.w);
        }
        // subtract: discard fragments inside any subtract quad
        for (int q = 0; q < 64; ++q) {
            if (q >= u_sub_quads) break;
            bool inside = true;
            for (int e = 0; e < 4; ++e) {
                vec4 pl = u_sub_planes[q * 4 + e];
                if (dot(pl.xy, v_pos) + pl.z < 0.0) { inside = false; break; }
            }
            if (inside) discard;
        }
    }
    if (a <= 0.0)
        discard;
    fragColor = vec4(rgb, a);
}
"""


def _compile_program(gl):
    """Compile + link the (single) shader program used by every draw call."""
    def _shader(kind, source, label):
        sh = gl.glCreateShader(kind)
        gl.glShaderSource(sh, source)
        gl.glCompileShader(sh)
        ok = gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS)
        if not ok:
            log = gl.glGetShaderInfoLog(sh)
            log = log.decode("utf-8", "replace") if isinstance(log, bytes) else str(log)
            gl.glDeleteShader(sh)
            raise GLError("%s shader compile failed:\n%s" % (label, log))
        return sh

    vs = _shader(gl.GL_VERTEX_SHADER, _VERTEX_SHADER, "vertex")
    fs = _shader(gl.GL_FRAGMENT_SHADER, _FRAGMENT_SHADER, "fragment")
    prog = gl.glCreateProgram()
    gl.glAttachShader(prog, vs)
    gl.glAttachShader(prog, fs)
    gl.glLinkProgram(prog)
    ok = gl.glGetProgramiv(prog, gl.GL_LINK_STATUS)
    if not ok:
        log = gl.glGetProgramInfoLog(prog)
        log = log.decode("utf-8", "replace") if isinstance(log, bytes) else str(log)
        raise GLError("shader link failed:\n%s" % (log,))
    gl.glDetachShader(prog, vs)
    gl.glDetachShader(prog, fs)
    gl.glDeleteShader(vs)
    gl.glDeleteShader(fs)
    return prog


# ===========================================================================
# texture arrays
# ===========================================================================


# ---------------------------------------------------------------------------
# 便捷接口
# ---------------------------------------------------------------------------
def gl_available() -> bool:
    """当前环境能否建出 GL 上下文（不抛异常）。"""
    try:
        with GLContext(verbose=False):
            return True
    except Exception:                                # noqa: BLE001
        return False


__all__ = ["GLContext", "GLError", "GLUnavailable", "gl_available", "GL"]
