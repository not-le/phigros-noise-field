# -*- coding: utf-8 -*-
"""噪域的 GPU 合成路径（OpenGL 3.3+）。

分工（和参考渲染器一致）：

* **CPU**：每帧只算低分辨率的掩码 RT（1/8 屏的 compose/effect/ready…，几毫秒）；
* **GPU**：把原本最贵的逐像素数学（``field.active_block``：位移、颗粒、spark、HSV、
  ``SrcAlpha/OneMinusSrcAlpha`` 混合）整段搬进一个全屏片元着色器（1–2 ms）。

用法::

    from noisefield.gpu import GPURenderer
    r = GPURenderer(1920, 1080)          # 内部自己建离屏 GL 上下文
    for i in range(n):
        frame = r.render(frame, t=i / 60.0, blocks=blocks)   # 原地返回新帧
    r.close()

如果宿主已经有 GL 上下文（自己的引擎/播放器里），把 ``gl=OpenGL.GL`` 传进来即可，
本类不会再建窗口。Linux/macOS 请用 EGL/glfw/moderngl 建上下文后这样传。

依赖：``PyOpenGL``（Windows 上不需要 glfw/moderngl，上下文由 :mod:`noisefield.glctx` 用
ctypes 建）。
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

from . import area as _area
from . import field as _field

__all__ = ["GPURenderer", "gpu_available"]


def gpu_available() -> bool:
    """当前环境能否建出 GL 上下文并编译噪域着色器（不抛异常）。"""
    try:
        from .glctx import gl_available
        return bool(gl_available())
    except Exception:                                   # noqa: BLE001
        return False


class GPURenderer:
    """噪域 GPU 合成器：低分辨率掩码在 CPU，全屏合成在 GPU。"""

    def __init__(self, width: int, height: int, *, gl=None, context=None,
                 materials=None, verbose: bool = False) -> None:
        self.w = int(width)
        self.h = int(height)
        if self.w <= 0 or self.h <= 0:
            raise ValueError("width/height 必须为正")
        self._owns_ctx = False
        if gl is None:
            from .glctx import GLContext, _gl
            self._ctx = context or GLContext(verbose=verbose)
            self._ctx.__enter__()
            self._owns_ctx = True
            gl = _gl()
        else:
            self._ctx = context
        self.gl = gl
        self.materials = materials or _field.load_materials()

        from .field_gl import GLBlockField
        self._bf = GLBlockField(gl, self.w, self.h, self.materials)
        self._build_target()

    # -- 帧缓冲 ---------------------------------------------------------------
    def _build_target(self) -> None:
        gl = self.gl
        self._tex = int(gl.glGenTextures(1))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB8, self.w, self.h, 0,
                        gl.GL_RGB, gl.GL_UNSIGNED_BYTE, None)
        self._fbo = int(gl.glGenFramebuffers(1))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                                  gl.GL_TEXTURE_2D, self._tex, 0)
        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("frame FBO 不完整: 0x%04X" % status)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        self._read_buf = np.empty((self.h, self.w, 3), np.uint8)

    # -- 渲染 ---------------------------------------------------------------
    def render(self, frame: np.ndarray, t: float, blocks=None, chart=None) -> np.ndarray:
        """把噪域叠到 ``frame`` 上并返回新帧（``(H, W, 3) uint8``）。

        ``t`` 是**谱面时间**（已含谱面 offset）。``blocks`` 可以是
        ``blockAreaList`` / :class:`noisefield.Chart` / 任意带 ``blocks`` 的对象。
        """
        if blocks is None:
            blocks = chart
        if blocks is None:
            raise ValueError("需要 blocks（blockAreaList）或 chart")
        chart_obj = blocks if not isinstance(blocks, (list, tuple)) else None
        if chart_obj is None:
            chart_obj = _area_chart(blocks)
        tc = float(t) + _chart_offset(chart_obj)

        groups = _area.block_groups(chart_obj, tc, self.w, self.h, _field)
        inputs = _field.gpu_inputs(tc, groups, self.w, self.h, self.materials)
        _flip_low_res(inputs)

        gl = self.gl
        frame = np.asarray(frame, dtype=np.uint8)
        if frame.shape[:2] != (self.h, self.w):
            raise ValueError("frame 尺寸 %s 与渲染器 %dx%d 不一致"
                             % (frame.shape[:2], self.h, self.w))
        # GL 纹理第 0 行是图像底部：上传前翻一次，读回后再翻回来
        flipped = np.ascontiguousarray(np.flipud(frame))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.w, self.h,
                           gl.GL_RGB, gl.GL_UNSIGNED_BYTE,
                           flipped.ctypes.data_as(_void_p(gl)))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo)
        gl.glViewport(0, 0, self.w, self.h)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glColorMask(True, True, True, True)
        self._bf.upload(inputs)
        self._bf.draw()
        gl.glReadPixels(0, 0, self.w, self.h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE,
                        self._read_buf.ctypes.data_as(_void_p(gl)))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        return np.ascontiguousarray(np.flipud(self._read_buf))

    def close(self) -> None:
        try:
            if getattr(self, "_bf", None) is not None:
                self._bf.close()
        except Exception:                               # noqa: BLE001
            pass
        try:
            gl = self.gl
            gl.glDeleteFramebuffers(1, [self._fbo])
            gl.glDeleteTextures([self._tex])
        except Exception:                               # noqa: BLE001
            pass
        if self._owns_ctx and self._ctx is not None:
            try:
                self._ctx.__exit__(None, None, None)
            except Exception:                           # noqa: BLE001
                pass
            self._ctx = None

    def __enter__(self) -> "GPURenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


#: CPU 算出来的低分辨率 RT 是「图像行序」（第 0 行 = 画面顶部），而 GLSL 里 uv 的 v 向上
#: （v = 0 = 画面底部），所以上传前要翻一次行序，否则掩码整块上下颠倒。
_FLIP_KEYS = ("compose", "effect", "ready", "disn", "diss", "parmask", "fade", "preview")


def _flip_low_res(inputs: dict) -> None:
    for k in _FLIP_KEYS:
        v = inputs.get(k)
        if isinstance(v, np.ndarray) and v.ndim >= 2:
            inputs[k] = np.ascontiguousarray(np.flipud(v))
    puv = inputs.get("preview_uv")
    if isinstance(puv, (tuple, list)) and puv:
        inputs["preview_uv"] = tuple(
            np.ascontiguousarray(np.flipud(x)) if isinstance(x, np.ndarray) else x
            for x in puv)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _void_p(gl):
    return ctypes.c_void_p


def _chart_offset(chart) -> float:
    try:
        return float(getattr(chart, "offset", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _area_chart(blocks):
    from . import Chart
    return Chart(blocks)