# -*- coding: utf-8 -*-
"""噪域（Phigros ``BlockArea``）渲染的独立实现。

本包只做一件事：把谱面里的 ``blockAreaList`` 渲染成屏幕上的「噪域」遮罩
（多 Pass 全屏合成，形状会随 ``moveEvents`` / ``scaleEvents`` / ``rotateEvents``
变化），并叠加到任意 ``(H, W, 3) uint8`` RGB 帧上。**不依赖任何渲染器主干**，
只需要 ``numpy`` 与 ``Pillow``。

最小用法::

    import numpy as np
    from noisefield import apply_frame

    blocks = [...]                      # 谱面 JSON 里的 blockAreaList 原样传进来
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = apply_frame(frame, blocks, t=12.5)          # t = 谱面时间（秒）

需要反复渲染同一张谱面时用 :func:`make_renderer`（会缓存块几何/纹理）::

    from noisefield import make_renderer

    r = make_renderer(blocks, offset=-0.08)           # offset = 谱面 offset
    for i in range(frames):
        out = r.draw(out, t=i / 60.0)                 # 原地绘制并返回
"""
from __future__ import annotations

import os
import types

from . import field
from . import area
from .area import (
    BlockArea,
    BlockAreaRenderer,
    BlockSample,
    apply_frame as _apply_frame_raw,
    block_state,
    has_block_areas,
    normalize_mode,
    parse_block_areas,
    sample_block,
    should_render,
)
from .field import (
    BlockFieldMaterials,
    DEFAULT_PARAMS,
    active_block,
    apply_block_field,
    apply_block_field_scene,
    gpu_inputs,
    load_materials,
)

__version__ = "1.0.0"

__all__ = [
    "Chart",
    "BlockArea",
    "BlockAreaRenderer",
    "BlockFieldMaterials",
    "DEFAULT_PARAMS",
    "active_block",
    "apply_block_field",
    "apply_block_field_scene",
    "apply_frame",
    "block_state",
    "gpu_inputs",
    "has_block_areas",
    "load_materials",
    "make_renderer",
    "normalize_mode",
    "parse_block_areas",
    "sample_block",
    "set_asset_dir",
    "should_render",
    "GPURenderer",
    "gpu_available",
    "__version__",
]


def __getattr__(name):
    """GPU 路径惰性导入：``import noisefield`` 不需要 PyOpenGL。"""
    if name in ("GPURenderer", "gpu_available"):
        from . import gpu as _gpu
        return getattr(_gpu, name)
    raise AttributeError(name)


class Chart:
    """最小谱面容器：噪域渲染只需要 ``blockAreaList`` 与 ``offset``。

    ``block_area_list`` 可以直接传谱面 JSON 里的原始列表（``list[dict]``），
    也可以传已经解析好的 :class:`BlockArea` 列表。
    """

    def __init__(self, block_area_list=None, offset: float = 0.0):
        if block_area_list is None:
            blocks: list = []
        elif block_area_list and isinstance(block_area_list[0], BlockArea):
            blocks = list(block_area_list)
        else:
            blocks = parse_block_areas(block_area_list)
        self.blocks = blocks
        self.block_areas = blocks
        self.offset = float(offset)


def _as_chart(blocks) -> Chart:
    if isinstance(blocks, Chart):
        return blocks
    if hasattr(blocks, "blocks") or hasattr(blocks, "block_areas"):
        return blocks                      # 已经是某种 chart 对象
    return Chart(blocks)


def apply_frame(frame, blocks, t: float, projector=None, *, noise_mode: str = "on"):
    """把噪域叠加到一帧上，返回新帧（不改输入）。

    Parameters
    ----------
    frame : ``(H, W, 3) uint8`` 的 numpy 数组
    blocks : ``blockAreaList``（``list[dict]``）或 :class:`Chart` / 带 ``blocks`` 的对象
    t : 谱面时间（秒）
    projector : 可选的投影器（只需要 ``width`` / ``height``，本实现按全屏百分比工作）
    noise_mode : ``"on"`` / ``"auto"`` / ``"off"``；``auto`` 在无噪域的谱面上自动跳过
    """
    return _apply_frame_raw(frame, _as_chart(blocks), t, projector, noise_mode=noise_mode)


def make_renderer(block_area_list, *, offset: float = 0.0, noise_mode: str = "on"):
    """构造带缓存的渲染器：``r.draw(frame, tc)``，``tc`` 为已含 offset 的谱面时间。"""
    return BlockAreaRenderer(Chart(block_area_list, offset=offset), noise_mode=noise_mode)


def set_asset_dir(path: str) -> str:
    """覆盖贴图/材质目录（默认 ``<repo>/assets/block``）。

    想换成自己从 APK 导出的贴图时：把 ``materials.json`` 与
    ``Block*.png / *Noise*.png`` 放进同一目录后调用本函数，或直接设环境变量
    ``NOISEFIELD_ASSETS``。
    """
    p = os.path.abspath(path)
    field.ASSET_DIR = p
    area.ASSET_DIR = p
    # 噪波贴图候选表按 ASSET_DIR 生成
    area._NOISE_PATH_CANDIDATES = (
        os.path.join(p, "BlockNoise1.png"),
        os.path.join(p, "BlockNoise1_r8.png"),
        os.path.join(p, "block_noise_1.png"),
    )
    area._NOISE_SRC = None
    field._CACHE.clear()
    return p