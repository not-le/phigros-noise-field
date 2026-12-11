"""噪域（``BlockArea``，社区通称「红区」）的解析与 CPU 渲染。

“噪域”在官方谱面里是顶层的 ``blockAreaList``（只有 25 张谱面使用），运行时
由 ``GameInformation.BlockArea`` + ``BlockRender``（TypeDefIndex 3873）渲染成
多 Pass 全屏遮罩；证据见 ``audit/_decomp/blockarea.txt`` 与
``docs/apk_findings.md`` §15。

本模块只依赖 numpy + Pillow，和 :mod:`renderer` 解耦，GUI 预览可以直接调用
:func:`apply_frame`（纯函数、确定性、无状态）。

坐标
----
谱面里的 ``topRightPercentage`` / ``bottomLeftPercentage`` / ``moveEvents.endPosition``
/ 事件 ``anchor`` 都是**屏幕百分比**：x 向右、y 向上，0..1 是可见画面，超出
0..1 即出屏。官方 ``GetBlockGeometry``（0x1CDE4B8）的映射是::

    P'     = (P - 0.5) * screenSize          # screenSize = (10*aspect, 10) 世界单位
    size   = topRight' - bottomLeft'
    center = (topRight' + bottomLeft') * 0.5

按固定高度投影，``P' -> 像素`` 等价于 ``px = P.x * width``、``py = (1-P.y) * height``
（见 :mod:`layout` 的 ``WORLD_HEIGHT = 10``），所以这里直接用画面宽高换算。

事件语义（``UpdateBlockInfo`` 0x1CDF338 / ``Interpolate*Event``）
----------------------------------------------------------------
* ``moveEvents``：``endPosition`` 是“缩放前”的方块中心；没有显式 start，逐段
  从前一个事件的 ``endPosition`` 线性/缓动插值到当前事件。
* ``scaleEvents``：``scale`` 是**倍率**（1.0 = 原始大小），围绕 ``anchor``（屏幕
  百分比点）缩放；``easeTypeX/Y`` 分别管 x/y。谱面 JSON 实际带这个字段（25 张
  谱面都有），代码里也容错缺失。
* ``rotateEvents``：``rotation`` 单位度，围绕 ``anchor`` 旋转。
* 缓动：0=线性、1..12=Sine/Quad/Cubic/Quart 的 In/Out/InOut、13=Zero（保持）、
  14=One（瞬间到终点）；未知类型按线性兜底。

状态机（``docs/apk_findings.md`` §15f）
---------------------------------------
===========  ==========================  ========================================
阶段          时间区间                    视觉
===========  ==========================  ========================================
appear       ``[appear, enable)``        ReadyBlock：暗红底 + 白色高光带扫过
enable       ``[enable, disable)``       ActiveBlock：暗红填充 α0.667 + 亮红边
                                        α0.8 + 红色噪波
disable      ``[disable, disappear)``    DisabledBlock：暗红 α0.40 + 白边 α1.0
disappear    ``>= disappear``            不渲染
===========  ==========================  ========================================

``disappear_time <= disable_time``（很多老谱面写 0）按“没有 disable/disappear
阶段”处理：一直画到 ``disable_time``。

减法噪域 ``isSubtract``
-----------------------
官方是 ``normalBlockRT - subtractBlockRT``（``Unlit/BlockCompose``），不是
stencil。CPU 侧：先把普通块画到帧上，再把 subtract 块覆盖的区域**还原成画之前
的像素**（等价于从普通噪域里抠洞）；只有普通块存在时才需要还原。
"""
from __future__ import annotations

import bisect
import collections
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

# ===========================================================================
# 视觉常量 —— 全部集中在这里，反汇编结论变化时只改这一段
# 来源：docs/apk_findings.md §15c / audit/_decomp/blockarea.txt
# ===========================================================================

#: ActiveBlock（enable 阶段）填充色 / 透明度
#: 红噪域主体（BlockCompose 的 subtract 层）——实机参考为深红、高饱和
RED_LAYER_FILL_RGB = (225, 58, 26)
RED_LAYER_FILL_ALPHA = 0.72
RED_LAYER_EDGE_RGB = (255, 84, 84)
RED_LAYER_EDGE_ALPHA = 0.5
RED_LAYER_DISABLE_RGB = (120, 36, 34)
RED_LAYER_DISABLE_ALPHA = 0.40
ENABLE_FILL_RGB = (198, 110, 108)          # _FillColor (0.7132, 0.2355, 0.2355)
ENABLE_FILL_ALPHA = 0.667                # _FillOpacity
#: ActiveBlock 描边（亮红）
ENABLE_EDGE_RGB = (255, 84, 84)          # _EdgeColor (1.0, 0.3302, 0.3302)
ENABLE_EDGE_ALPHA = 0.800                # _EdgeOpacity

#: DisabledBlock（disable 阶段）填充色 / 透明度
DISABLE_FILL_RGB = (132, 60, 58)         # _FillColor (0.4970, 0.1377, 0.1377)
DISABLE_FILL_ALPHA = 0.40                # _FillOpacity
#: DisabledBlock 描边（白）
DISABLE_EDGE_RGB = (255, 255, 255)       # _EdgeColor (1,1,1,1)
DISABLE_EDGE_ALPHA = 1.0                 # _EdgeOpacity

#: ReadyBlock（appear 阶段）白色高光带：_ShineSpeed / _ShineBrightness / _ShineColor
APPEAR_FILL_RGB = DISABLE_FILL_RGB       # ReadyBlock 复用 disabled 底图
APPEAR_FILL_ALPHA = DISABLE_FILL_ALPHA
APPEAR_EDGE_RGB = DISABLE_EDGE_RGB
APPEAR_EDGE_ALPHA = DISABLE_EDGE_ALPHA
SHINE_COLOR = (255, 255, 255)
SHINE_SPEED = 37.9                       # _ShineSpeed（每秒扫过 37.9 个周期）
SHINE_BRIGHTNESS = 0.12                  # _ShineBrightness
#: 高光带宽度（0..1，相对方块短边）与倾斜度；shader 无源码，按 uniform 语义重建
SHINE_WIDTH = 0.16
SHINE_SLOPE = 0.35

#: 噪波染色（ActiveBlock._NoiseTint）。v1 用平涂填充，噪波暂不逐像素叠加。
NOISE_TINT = (255, 0, 0)
NOISE_RADIUS = 0.48
NOISE_EVO_SPEED = 0.03

#: 描边像素宽（1080p 基准，按画面高度缩放；官方 _BackgroundPixelScale=6.0）
EDGE_WIDTH_PX = 3.0
#: 噪域叠在音符上方还是下方。游戏里噪域是判定线/音符的下层背景，
#: 先按“在音符下方”实现；改 True 即可翻到音符上方（renderer 会读它）。
#: 噪域与音符的前后序。实测（ACCEPTANCE §11.31，10 帧绝对误差和）：
#:   音符在噪域上方 = 183.9；噪域在音符上方 = 199.8
#: 所以实机里音符是画在噪域上面的（与 blockarea.txt 里推测的 sortingOrder 相反，
#: 以实测为准）。
BLOCK_AREA_ABOVE_NOTES = False

#: anchor 语义：``screen`` = 屏幕百分比点（UpdateBlockInfo 0x1CDF338 实测是
#: ``(anchor-0.5)*screenSize``）；``rect`` = 文档摘要里的 rectMin+anchor*rectSize。
#: 实测数据在 t=3.118s（Desultory 第一条）用 screen 语义才会出现底部/顶部薄条。
ANCHOR_SPACE = "screen"

#: 减法擦除阈值（`SubtractBlockBlender` 材质序列化值，2026-12-07 从 sharedassets12 读出：
#: `_ClampThresholdLow=0.09` / `_ClampThresholdHigh=0.12`；shader 里是
#: `greaterThanEqual(mask, low/high)` 二值比较，不是 smoothstep）。
#: CPU 侧掩码本身已是 0/1 硬值，阈值只影响"0 算不算通过"，故实现里不参与运算，
#: 这里仅保留真值供对拍。见 docs/NOISE_EDGE_BILINEAR_20261207.md §8-4。
CLAMP_THRESHOLD_LOW = 0.09
CLAMP_THRESHOLD_HIGH = 0.12


# ===========================================================================
# 缓动
# ===========================================================================
def ease_value(ease_type: int, t: float) -> float:
    """把线性进度 ``t``（已夹到 0..1）按官方 ``easeType`` 变成缓动进度。

    2026-12-03 D04 修正：旧实现把 1..3 写成 Sine、4..12 的族对应关系也错位，
    且 13 当成"到点才跳"。按 `GetEase.Instantiation 0x1CCB448` 的完整反汇编重写：

    ====== ==========================================
    type   含义（101 采样表，`GetEaseWithProgress 0x1CCB160` 线性插值）
    ====== ==========================================
    0      线性 ``x``
    1/2/3  Quad In / Out / InOut（n=2）
    4/5/6  Cubic In / Out / InOut（n=3）
    7/8/9  Quart In / Out / InOut（n=4）
    10/11/12 Quint In / Out / InOut（n=5）
    13     恒 0（表全 0）
    14     恒 1（表全 1）
    15     AnimationCurve（无曲线数据）→ 线性兜底
    ====== ==========================================

    In = x^n；Out = 1-(1-x)^n；InOut = 0.5*(2x)^n (x<0.5) / 1-0.5*(2-2x)^n。
    """
    t = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    e = int(ease_type or 0)
    if e in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        n = (e - 1) // 3 + 2                     # 1..3→2, 4..6→3, 7..9→4, 10..12→5
        phase = (e - 1) % 3
        if phase == 0:                            # In
            return t ** n
        if phase == 1:                            # Out
            return 1.0 - (1.0 - t) ** n
        if t < 0.5:                               # InOut
            return 0.5 * (2.0 * t) ** n
        return 1.0 - 0.5 * (2.0 - 2.0 * t) ** n
    if e == 13:
        return 0.0                                # 表全 0：恒保持起点
    if e == 14:
        return 1.0                                # 表全 1：瞬间到终点
    return t                                      # 0 / 15 / 未知 → 线性


@dataclass(slots=True)
class MoveEvent:
    time: float
    x: float = 0.5
    y: float = 0.5
    ease_x: int = 0
    ease_y: int = 0


@dataclass(slots=True)
class ScaleEvent:
    time: float
    anchor_x: float = 0.5
    anchor_y: float = 0.5
    scale_x: float = 1.0
    scale_y: float = 1.0
    ease_x: int = 0
    ease_y: int = 0


@dataclass(slots=True)
class RotateEvent:
    time: float
    anchor_x: float = 0.5
    anchor_y: float = 0.5
    rotation: float = 0.0
    ease: int = 0


@dataclass(slots=True)
class BlockArea:
    """一条 ``blockAreaList`` 条目（字段与官方 ``GameInformation.BlockArea`` 一致）。"""

    top_right: tuple[float, float] = (1.0, 1.0)
    bottom_left: tuple[float, float] = (0.0, 0.0)
    appear_time: float = 0.0
    enable_time: float = 0.0
    disable_time: float = math.inf
    disappear_time: float = math.inf
    is_subtract: bool = False
    move_events: list[MoveEvent] = field(default_factory=list)
    scale_events: list[ScaleEvent] = field(default_factory=list)
    rotate_events: list[RotateEvent] = field(default_factory=list)
    raw: dict = field(default_factory=dict, repr=False)

    # --- 基础矩形（屏幕百分比，已归一化 x/y 顺序） -----------------------
    @property
    def left(self) -> float:
        return min(self.top_right[0], self.bottom_left[0])

    @property
    def right(self) -> float:
        return max(self.top_right[0], self.bottom_left[0])

    @property
    def bottom(self) -> float:
        return min(self.top_right[1], self.bottom_left[1])

    @property
    def top(self) -> float:
        return max(self.top_right[1], self.bottom_left[1])

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) * 0.5, (self.bottom + self.top) * 0.5)


#: 兼容旧名字（``chart.Block``）
Block = BlockArea


# ===========================================================================
# 解析
# ===========================================================================
def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalise_anchor(x: Any, y: Any) -> tuple[float, float]:
    """事件 anchor：**相对该块自身 rect 的归一化点**（0..1，可以越界）。

    ★ 2026-12-03 D02b 修正：早先按“屏幕百分比，>10 就当 0..100 除 100”处理，
    但 `UpdateBlockInfo` **0x1CDF338** 把 anchor 写回 `blockInfo+0x10/0x18` 之后，
    `GetBlockGeometry(anchor)` **0x1CDE4B8** 统一做 `(P-0.5)*screenSize`；
    `UpdateRotation` 0x1CDEAAC 也是 `(anchor + (-0.5,-0.5)) * screenSize`。
    如果 anchor 真是 0..1 屏幕百分比，0x40 的 `-0.5` 就该配 `screenSize*2`；官方是 `*0.5`，
    两处的 `-0.5` 只有在“anchor 是 rect 内归一化点”时才自洽（1 个 rect 宽度 ↔ 1 个屏幕位移单位）。
    实测旁证：Petrichor IN 第 372 块 `anchor=(-0.5,-0.5)`、`endPosition=(0.7,-0.5)` —— 若按屏幕
    百分比解释 anchor 会跑到屏幕左外 100%，与同一文件的 endPosition 范围不符。
    """
    return _f(x, 0.5), _f(y, 0.5)


def _parse_move_events(raw: Any) -> list[MoveEvent]:
    out: list[MoveEvent] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        pos = item.get("endPosition") or {}
        t = _f(item.get("time"), 0.0)
        out.append(MoveEvent(
            time=t,
            x=_f(pos.get("x"), 0.5),
            y=_f(pos.get("y"), 0.5),
            ease_x=_i(item.get("easeTypeX", item.get("easeType")), 0),
            ease_y=_i(item.get("easeTypeY", item.get("easeType")), 0),
        ))
    out.sort(key=lambda e: e.time)
    return out


def _parse_scale_events(raw: Any) -> list[ScaleEvent]:
    out: list[ScaleEvent] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        anchor = item.get("anchor") or {}
        ax, ay = _normalise_anchor(anchor.get("x"), anchor.get("y"))
        scale = item.get("scale") or {}
        out.append(ScaleEvent(
            time=_f(item.get("time"), 0.0),
            anchor_x=ax,
            anchor_y=ay,
            scale_x=_f(scale.get("x"), 1.0),
            scale_y=_f(scale.get("y"), 1.0),
            ease_x=_i(item.get("easeTypeX", item.get("easeType")), 0),
            ease_y=_i(item.get("easeTypeY", item.get("easeType")), 0),
        ))
    out.sort(key=lambda e: e.time)
    return out


def _parse_rotate_events(raw: Any) -> list[RotateEvent]:
    out: list[RotateEvent] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        anchor = item.get("anchor") or {}
        ax, ay = _normalise_anchor(anchor.get("x"), anchor.get("y"))
        out.append(RotateEvent(
            time=_f(item.get("time"), 0.0),
            anchor_x=ax,
            anchor_y=ay,
            rotation=_f(item.get("rotation"), 0.0),
            ease=_i(item.get("easeType"), 0),
        ))
    out.sort(key=lambda e: e.time)
    return out


def parse_block_areas(raw_list: Any) -> list[BlockArea]:
    """把谱面 JSON 的 ``blockAreaList`` 解析成 :class:`BlockArea` 列表（容错）。"""
    out: list[BlockArea] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        tr = item.get("topRightPercentage") or {}
        bl = item.get("bottomLeftPercentage") or {}
        try:
            trx, try_ = float(tr.get("x", 1.0)), float(tr.get("y", 1.0))
            blx, bly = float(bl.get("x", 0.0)), float(bl.get("y", 0.0))
        except (TypeError, ValueError):
            continue
        # 个别旧谱面把 0..1 百分比写成 0..100（同一张谱面里混着两种）
        corner_scale = 100.0 if max(abs(trx), abs(try_), abs(blx), abs(bly)) > 10.0 else 1.0
        trx, try_, blx, bly = trx / corner_scale, try_ / corner_scale, blx / corner_scale, bly / corner_scale
        if not all(math.isfinite(v) for v in (trx, try_, blx, bly)):
            continue
        disable = _f(item.get("disableTime"), math.inf)
        disappear = _f(item.get("disappearTime"), math.inf)
        out.append(BlockArea(
            top_right=(trx, try_),
            bottom_left=(blx, bly),
            appear_time=_f(item.get("appearTime"), 0.0),
            enable_time=_f(item.get("enableTime"), _f(item.get("appearTime"), 0.0)),
            disable_time=disable,
            disappear_time=disappear,
            is_subtract=bool(item.get("isSubtract", False)),
            move_events=_parse_move_events(item.get("moveEvents")),
            scale_events=_parse_scale_events(item.get("scaleEvents")),
            rotate_events=_parse_rotate_events(item.get("rotateEvents")),
            raw=item,
        ))
    return out


def has_block_areas(chart: Any) -> bool:
    """该谱面是否有噪域（``chart.blocks`` 非空；兼容 ``chart.block_areas``）。"""
    blocks = getattr(chart, "blocks", None)
    if blocks is None:
        blocks = getattr(chart, "block_areas", None)
    return bool(blocks)


def normalize_mode(value: Any) -> str:
    """``--noise-field`` 取值归一化：off / auto / on。"""
    mode = str(value or "off").strip().lower()
    return mode if mode in ("off", "auto", "on") else "off"


def should_render(mode: Any, chart: Any) -> bool:
    """该模式 + 该谱面是否真的需要叠加噪域。"""
    return normalize_mode(mode) != "off" and has_block_areas(chart)


# ===========================================================================
# 状态机 / 事件采样
# ===========================================================================
def block_state(block: BlockArea, t: float) -> str | None:
    """返回 ``t``（谱面时间，秒）时的状态：appear/enable/disable/None。

    ★ 2026-12-05 修「闪一下的预告块被画成生效噪域」（Message IN t=10.64 combo 9）：
    谱面里有一批**只做预告、从不生效**的块，导出的 ``enableTime == disableTime``
    （例：Message IN #38 `appear=enable=disable=10.43, disappear=10.84`）。
    旧逻辑在 ``t >= disable_time`` 时直接判成 ``disable``（= HiddenAfter，按 APK
    是"生效块的颜色淡出"→ 我们画成带纹理的噪域），于是整条竖带闪成**生效态**；
    实机这一组只是 `Disabled` 预告层（淡红、无噪域）。
    判定：``enable_time >= disable_time`` ⇒ 这块**从未 active**，整个生命周期都算
    ``appear``（预告层）；只有真正 active 过的块（enable < disable）才在
    ``[disable, disappear)`` 走 ``disable``（颜色淡出）。
    """
    if not math.isfinite(t) or t < block.appear_time:
        return None
    if float(block.enable_time) >= float(block.disable_time):
        # 从未生效的预告块：可见窗口 = [appear, disappear)
        return "appear" if t < block.disappear_time else None
    if t < block.enable_time:
        return "appear"
    if t < block.disable_time:
        return "enable"
    if block.disappear_time > block.disable_time and t < block.disappear_time:
        return "disable"
    return None


def _segment(events: list, t: float) -> tuple[int, float] | None:
    """找 ``t`` 落在的区间：返回 ``(idx, linear_progress)``；t 在首事件前返回 None。"""
    if not events:
        return None
    times = [e.time for e in events]
    idx = bisect.bisect_right(times, t) - 1
    if idx < 0:
        return None
    if idx >= len(events) - 1:
        return idx, 1.0
    t0, t1 = events[idx].time, events[idx + 1].time
    if t1 <= t0:
        return idx + 1, 1.0
    return idx, (t - t0) / (t1 - t0)


def _move_units(block: BlockArea, t: float) -> tuple[float, float] | None:
    """该时刻插值出来的 ``endPosition``（**屏幕百分比中心**，见 :func:`_move_position`）。"""
    if not block.move_events:
        return None
    times = [e.time for e in block.move_events]
    idx = bisect.bisect_right(times, t) - 1
    if idx < 0:
        return None
    evs = block.move_events
    cur = evs[idx]
    if idx + 1 < len(evs):
        nxt = evs[idx + 1]
        span = nxt.time - cur.time
        p = 0.0 if span <= 0 else (t - cur.time) / span
        kx = ease_value(cur.ease_x, p)
        ky = ease_value(cur.ease_y, p)
        return (float(cur.x + (nxt.x - cur.x) * kx),
                float(cur.y + (nxt.y - cur.y) * ky))
    return float(cur.x), float(cur.y)


def _move_position(block: BlockArea, t: float) -> tuple[float, float] | None:
    """返回该时刻的**矩形中心**（屏幕百分比 0..1）；``None`` 表示没有 move 事件。

    ★ D02b 修正（2026-12-03）—— 依据：

    * `InterpolateMoveEvent` **0x1CDEF24**（尾部 0x1CDF034-0x1CDF04C）返回
      `(endPosition + (-0.5, -0.5)) * screenSize`，`screenSize` = `_ScreenParams * 0.5`
      = 屏幕的**半宽/半高**（像素）。
    * `UpdateMovement` **0x1CDEBFC**（0x1CDED38-0x1CDED48）
      `delta = interp - point`，`point` = 本块 rect 中心换算后的像素；
    * `UpdateBlockAnimations` 末尾（0x1CDE300/0x1CDE320）`set_localPosition(point + delta)`、
      `set_localScale(abs(scale))`；
    * `UpdateBlockInfo` **0x1CDF338**（0x1CDF3B8-0x1CDF3D8）反算出 rect：
      `center% = (localPos - 0.5*|scale|) / screenSize + 0.5`。

    综合（scale=1）得 **center% = endPosition** —— 即 `endPosition` 本身就是**屏幕百分比中心**，
    `(0.5, 0.5)` 时与 rect 原位置重合，`(0.0, 0.5)` 是屏幕左缘中点（Message AT 第 0 块就是这样）。
    旧实现返回的也是 `endPosition`，但它没有任何“无 move 事件时保持 rect 中心”的语义修正；
    本次修正的点在于**几何侧**：`GetBlockGeometry` **0x1CDE4B8** 的 `screenSize`
    是**半个屏幕**（`_ScreenParams*0.5`），所以 rect 百分比 → 像素必须 `x%=left+(right-left)·u`
    且 `x_px% ∈ 0..1` 映射整屏；
    move 事件本身**不**额外改造 —— `endPosition` 就是最终中心（这也是旧实现的语义，
    所以 move 语义不是 D02b 的修点；D02b 的修点是 rect→像素的 `screen = 半屏` 换算与 anchor 约定）。
    """
    units = _move_units(block, t)
    if units is None:
        return None
    return float(units[0]), float(units[1])


def _scale_at(block: BlockArea, t: float) -> tuple[float, float, float, float] | None:
    """返回 ``(scale_x, scale_y, anchor_x, anchor_y)``。"""
    seg = _segment(block.scale_events, t)
    if seg is None:
        return None
    idx, p = seg
    _k2 = float(__import__("os").environ.get("PHI_SCALE_MUL", "1") or 1.0)
    if p >= 1.0 and idx + 1 < len(block.scale_events):
        e = block.scale_events[idx + 1]      # t 在区间末端 -> 下一事件的值
        return e.scale_x * _k2, e.scale_y * _k2, e.anchor_x, e.anchor_y
    if idx >= len(block.scale_events) - 1:
        e = block.scale_events[-1]
        return e.scale_x * _k2, e.scale_y * _k2, e.anchor_x, e.anchor_y
    a, b = block.scale_events[idx], block.scale_events[idx + 1]
    px = ease_value(a.ease_x, p)
    py = ease_value(a.ease_y, p)
    _k = float(__import__("os").environ.get("PHI_SCALE_MUL", "1") or 1.0)
    return ((a.scale_x + (b.scale_x - a.scale_x) * px) * _k,
            (a.scale_y + (b.scale_y - a.scale_y) * py) * _k,
            a.anchor_x, a.anchor_y)


def _rotation_at(block: BlockArea, t: float) -> tuple[float, float, float] | None:
    """返回 ``(rotation_deg, anchor_x, anchor_y)``。"""
    seg = _segment(block.rotate_events, t)
    if seg is None:
        return None
    idx, p = seg
    if p >= 1.0 and idx + 1 < len(block.rotate_events):
        e = block.rotate_events[idx + 1]     # t 在区间末端 -> 下一事件的值
        return e.rotation, e.anchor_x, e.anchor_y
    if idx >= len(block.rotate_events) - 1:
        e = block.rotate_events[-1]
        return e.rotation, e.anchor_x, e.anchor_y
    a, b = block.rotate_events[idx], block.rotate_events[idx + 1]
    ease = ease_value(a.ease, p)
    _add = float(__import__("os").environ.get("PHI_ROT_ADD", "0") or 0.0)
    return (a.rotation + (b.rotation - a.rotation) * ease + _add,
            a.anchor_x, a.anchor_y)


# ===========================================================================
# 几何：一条 block 在某一时刻的屏幕四边形
# ===========================================================================
@dataclass(slots=True)
class BlockSample:
    """一条 block 在某一时刻的屏幕几何与视觉参数（自测会打印它）。"""

    block: BlockArea
    state: str
    quad: tuple[tuple[float, float], ...]   # 4 个像素点（TL/TR/BR/BL 顺序随旋转）
    rect: tuple[float, float, float, float]  # 未裁剪 bbox: (x0, y0, x1, y1)
    center: tuple[float, float]              # 像素中心
    size: tuple[float, float]                # 像素宽高
    rotation: float
    scale: tuple[float, float]
    fill_rgb: tuple[int, int, int]
    fill_alpha: float
    edge_rgb: tuple[int, int, int]
    edge_alpha: float
    shine: float                             # 0..1 高光带强度（appear 用）
    shine_phase: float = 0.0                 # 高光带在方块内的扫过位置 0..1
    red_layer: bool = False                  # True = 红噪域主体层（subtract）

    @property
    def is_subtract(self) -> bool:
        return bool(self.block.is_subtract)

    def bbox_intersect(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        x0 = max(0, int(math.floor(min(p[0] for p in self.quad))))
        y0 = max(0, int(math.floor(min(p[1] for p in self.quad))))
        x1 = min(width, int(math.ceil(max(p[0] for p in self.quad))) + 1)
        y1 = min(height, int(math.ceil(max(p[1] for p in self.quad))) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1


def _visual_for_state(block: BlockArea, state: str, t: float) -> tuple:
    """(fill_rgb, fill_alpha, edge_rgb, edge_alpha, shine)。"""
    if state == "appear":
        phase = (t * SHINE_SPEED) % 1.0
        # 高光带扫过：0..1 的相位映射成带中心；亮度是线强度的 0..1
        shine = SHINE_BRIGHTNESS * (1.0 - abs(phase * 2.0 - 1.0) * 0.35)
        return (APPEAR_FILL_RGB, APPEAR_FILL_ALPHA, APPEAR_EDGE_RGB,
                APPEAR_EDGE_ALPHA, max(0.0, min(1.0, shine)))
    if state == "enable":
        return (ENABLE_FILL_RGB, ENABLE_FILL_ALPHA, ENABLE_EDGE_RGB, ENABLE_EDGE_ALPHA, 0.0)
    if state == "disable":
        return (DISABLE_FILL_RGB, DISABLE_FILL_ALPHA, DISABLE_EDGE_RGB,
                DISABLE_EDGE_ALPHA, 0.0)
    return ((0, 0, 0), 0.0, (0, 0, 0), 0.0, 0.0)


def _safe_div(num: float, den: float) -> float:
    """``PreviewBlockControl.SafeDiv`` 0x1CDEE98：分母为 0 时返回 **1.0**。

    ★ 2026-12-05 修：旧实现返回 0.0。`SafeDiv` 的两个调用点
    （`UpdateScale` 0x1CDE838 / `InterpolateScaleEvent` 0x1CDF1CC）都是
    ``new / old`` 的比例；分母 0 时按 1.0 处理，才能让
    ``size = 0(旧值) * 1.0 = 0`` —— 也就是官方"块塌成 0 宽"的行为。返回 0
    会让比例链上出现乘 0，后面所有段都跟着塌掉。
    """
    return float(num) / float(den) if abs(den) > 1e-12 else 1.0


def _scale_override(block: BlockArea, t: float) -> tuple[float, float] | None:
    """``scaleEvents`` 的**生效窗口**：``t < scaleEvents[0].time`` 时恒为 ``(1, 1)``。

    证据（`PreviewBlockControl`）：

    * ``UpdateBlockAnimations`` **0x1CDE25C-0x1CDE2A0** 用
      ``GetBlockGeometry`` 拿到的原始 ``size`` 当输入，之后才调 `UpdateScale`；
    * ``UpdateScale`` **0x1CDE6A4** `FindCurrentEventIndex(scaleEvents, t)` 返回
      **-1** 时走 0x1CDE784 分支：``size = size``（见 0x1CDE788 ``ldp s8,s9,[x19,#0x10]``
      与 0x1CDE8A4 的返回值约定）→ **块保持原始大小**；
    * 谓词是 ``event.time < t``（0x1FDD1F8 ``b.hi``），所以 ``t == ev.time`` 时
      **该事件还没生效**（官方 t 就是"下一个事件"的下标）。

    旧实现把「当前事件索引」`idx` 当成「几何影响区间」，会导致：
    ``scaleEvents = [(1.0 @ t0), ..., (3.0 @ t4)]`` 里 ``[t0, t1)`` 整段被套上
    ``ease(0.0→1.0)`` 的首末段比例 —— Ametrine AT #8 的 ``scale.x = 0 @ 74.67``
    就因此被当成 1.0，那一秒屏中竖带没被挖掉（画面上看到的"条状噪域"）。
    """
    evs = block.scale_events
    if evs and t < float(evs[0].time) - 1e-9:
        return 1.0, 1.0
    return None


def _last_event_index(events, t: float) -> int | None:
    """``FindCurrentEventIndex<T>`` 0x1FDD180：返回 ``time <= t`` 的最后一个下标。"""
    if not events:
        return None
    idx = None
    for i, e in enumerate(events):
        if e.time <= t:
            idx = i
        else:
            break
    return idx


def _scale_state(block: BlockArea, t: float
                 ) -> tuple[float, float, list[tuple[float, float, float, float]]]:
    """复刻 ``UpdateScale`` **0x1CDE570**，返回 ``(sx, sy, nudges)``。

    * ``nudges`` = ``[(anchor_x%, anchor_y%, ratio_x, ratio_y), ...]``，依次把中心
      ``c = anchor + ratio*(c - anchor)`` 推走；**只有插值段才产生 nudge**。
    * 收尾分支 **0x1CDE88C-0x1CDE8BC**（"当前是最后一个事件"）只做
      ``size *= event.scale``、center 原样 ⇒ 单事件块的中心不会被缩放挪动。
    """
    evs = block.scale_events
    override = _scale_override(block, t)            # ★ 2026-12-05：事件窗口外恒为 1
    if override is not None:
        return override[0], override[1], []
    if not evs:
        return 1.0, 1.0, []
    # `FindCurrentEventIndex` 0x1FDD180 的谓词是 `<`（0x1FDD1F8 `b.hi`，
    # 严格大于才继续），所以「当前事件」= **最后一个 time <= t** 的事件；
    # 与 `block_state` 的 `[appear, disappear)` 约定一致 —— t 早于首事件时官方返回 -1，
    # 落到 0x1CDE784 分支（scale 不变 = 1.0）。旧实现走 `_last_event_index` 是对的，
    # 但把它套到「事件的几何影响区间」上就错了（见 `_scale_override`）。
    idx = _last_event_index(evs, t)
    if idx is None:
        return 1.0, 1.0, []
    a = evs[idx]
    # 官方 `UpdateScale` 0x1CDE790-0x1CDE8BC：`idx == 最后一个事件` 时
    # （0x1CDE7B4 `b.ge`）**不插值**，直接用 `a.scale`（0x1CDE890 `ldur d1,[x22,#0x24]`）。
    # ★ 2026-12-06 修「整屏噪域只铺了一半」（THTW IN 71.6 s：块宽 1939 px，
    #   中心被搬到屏幕左边缘 ⇒ 只有左半屏有噪域，实机是**上半屏铺满**）：
    #   收尾分支只跳过「当前段」的插值，**之前各段"绕 anchor 缩放"造成的中心
    #   漂移不能丢** —— `center = anchor + ratio*(center-anchor)` 每段都推一次，
    #   块心不落在 anchor 上时（本例 rect 中心 0.505、anchor 0.5、x 累计倍率 101）
    #   漂移累计 = 0.5 + (0.505-0.5)*101 = 1.005，正好把 1939 px 宽的块推回屏中。
    #   旧实现返回 `[]`（不漂移），中心留在 base 0.505，再叠加 move 的
    #   `(0-0.505)*screen` 就落到 0 —— 左半屏。
    if idx >= len(evs) - 1:
        nudges: list[tuple[float, float, float, float]] = []
        for j in range(idx):
            e0, e1 = evs[j], evs[j + 1]
            nudges.append((e0.anchor_x, e0.anchor_y,
                           _safe_div(e1.scale_x, e0.scale_x),
                           _safe_div(e1.scale_y, e0.scale_y)))
        return abs(float(a.scale_x)), abs(float(a.scale_y)), nudges
    b = evs[idx + 1]
    span = b.time - a.time
    p = 0.0 if span <= 0 else (t - a.time) / span
    # 0x1CDE81C-0x1CDE82C：`clamp(ease, 0, 1)`；`b.scale - a.scale`；`a.scale + diff*ease`。
    kx = ease_value(a.ease_x, p)
    ky = ease_value(a.ease_y, p)
    kx = 0.0 if kx < 0.0 else (1.0 if kx > 1.0 else kx)
    ky = 0.0 if ky < 0.0 else (1.0 if ky > 1.0 else ky)
    ix = a.scale_x + (b.scale_x - a.scale_x) * kx
    iy = a.scale_y + (b.scale_y - a.scale_y) * ky
    # 0x1CDE838 / 0x1CDE84C：`ratio = SafeDiv(插值值, a.scale)`。
    # ★ `SafeDiv`（0x1CDEE98）在分母为 0 时返回 **1.0**（不是 0）：这样下游
    #   `size = 0 * 1 = 0` —— 和官方"块宽度塌成 0"的观感一致。旧实现返回 0，
    #   把 `size = 0 * 0` 变成链上的 0，又让后续段的比例一起错。
    rx = _safe_div(ix, a.scale_x)
    ry = _safe_div(iy, a.scale_y)
    sx, sy = rx, ry
    nudges: list[tuple[float, float, float, float]] = [
        (a.anchor_x, a.anchor_y, rx, ry)]
    # 0x1CDE6D8-0x1CDE778：把 `idx` 之前**每一段的整段长度**（a.scale→b.scale）
    # 依次叠回去，中心也按同一比例围绕 anchor 推。scale 都是复合值，所以
    # `old.scale * SafeDiv(next.scale, old.scale) == next.scale`（分母非 0 时）。
    for j in range(idx):
        e0, e1 = evs[j], evs[j + 1]
        qx = _safe_div(e1.scale_x, e0.scale_x)
        qy = _safe_div(e1.scale_y, e0.scale_y)
        nudges.append((e0.anchor_x, e0.anchor_y, qx, qy))
    # ★ 2026-12-05 修“噪域整屏铺满”：**尺寸必须是"当前绝对 scale"，不是整条比例链的乘积**。
    # `UpdateScale` 每帧跑一次、按 `old.scale * SafeDiv(next.scale, old.scale)` 逐帧
    # 递推（== 绝对尺度），我们把它当成"从首事件到现在的累乘"，当首事件 scale 很小
    # （比如 Petrichor #355 首事件 x=0.025 → 1.0）时乘积会算成 **40 倍**，
    # 640 px 宽的块变成 25600 px，把整屏噪域全填满（实机那一帧几乎没有噪域）。
    # 收尾分支（最后一个事件）本来就直接返回 `a.scale`（绝对），这里与之统一。
    sx, sy = abs(ix), abs(iy)
    return sx, sy, nudges


def _rotation_state(block: BlockArea, t: float
                    ) -> tuple[float, list[tuple[float, float, float]]]:
    """复刻 ``UpdateRotation`` **0x1CDE8EC**，返回 ``(角度, nudges)``。

    * 角度是 ``set_eulerAngles(0,0,angle)`` 0x1CDE334 用的**绝对角**；
    * ``nudges`` = ``[(anchor_x%, anchor_y%, Δdeg), ...]``，**按谱面事件顺序**
      （先 j=0..idx-1 的整段，再当前段的插值部分），每段把中心
      ``c = RotateAroundAnchor(c, anchor_j, Δ_j)`` 推一次
      （0x1CDEA54-0x1CDEAD8 的循环 = 整段；0x1CDEB18-0x1CDEB98 = 当前段插值）；
    * 收尾分支 **0x1CDEBA0-0x1CDEBA8**（``idx == 最后一个事件``，
      0x1CDEB10 ``b.ge``）：只把角度取 ``event.rotation``
      （0x1CDEBA4 ``ldr s10,[x20,#0x20]``），**中心保持循环累积的结果**
      （s8/s9 直接进 0x1CDEBA8 的返回）—— 最后一个事件自己的 Δ 不参与，
      但**前面 all 段的旋转位移一律保留**。

    ★ 2026-12-07 修「ハテ AT t≈83.8 垂直中线一大团噪域」（实机截图 combo 530 /
      score 0380100 = 谱面 83.8095 s）：
      旧实现在 ``idx >= len(evs)-1`` 时直接 ``return angle, []`` —— 等于把
      "绕锚点转过去"的中心**搬回 rect 中心**，于是 12 个不同角度
      （15°/45°/…/−165°）的窄条全都叠回同一条竖线上，噪域连成一整块。
      按上面的收尾分支，位移必须保留：这些块的 ``anchor`` 落在
      ``(0.5, 0.6)/(0.5, 0.9)/(0.5, 1.0)`` 这类离 rect 中心 0.1~0.5 屏高的位置，
      转完之后各条落在以锚点为心、半径 = |center−anchor| 的圆弧上 ——
      实机就是实机画的"沿弧线一段一段、向外运动"的噪域。
      与 :func:`_scale_state` 的收尾分支（2026-12-06 那次修 THTW IN 71.6 s
      漂移丢失）是同一处逻辑，旋转这边当时漏改了。
    """
    evs = block.rotate_events
    idx = _last_event_index(evs, t)
    if idx is None:
        return 0.0, []
    if idx >= len(evs) - 1:
        if os.environ.get("PHI_BLOCK_ROT_LEGACY") == "1":
            # A/B 用：2026-12-07 修之前的旧行为（中心搬回 rect 中心）
            return float(evs[-1].rotation), []
        # 只取角度；中心位移 = 前面每一段整段旋转的累积（不归零）
        nudges: list[tuple[float, float, float]] = [
            (evs[j].anchor_x, evs[j].anchor_y,
             evs[j + 1].rotation - evs[j].rotation)
            for j in range(idx)]
        return float(evs[-1].rotation), nudges
    a, b = evs[idx], evs[idx + 1]
    span = b.time - a.time
    p = 0.0 if span <= 0 else (t - a.time) / span
    angle = a.rotation + (b.rotation - a.rotation) * ease_value(a.ease, p)
    # 官方顺序：循环里先把 j<idx 的整段推完（0x1CDEA54 起），再处理当前段
    nudges: list[tuple[float, float, float]] = [
        (evs[j].anchor_x, evs[j].anchor_y, evs[j + 1].rotation - evs[j].rotation)
        for j in range(idx)]
    nudges.append((a.anchor_x, a.anchor_y, angle - a.rotation))
    return float(angle), nudges


def sample_block(block: BlockArea, t: float, width: int, height: int) -> BlockSample | None:
    """采样一条 block（``t`` 是**谱面时间**秒）。非活动时间返回 None。"""
    state = block_state(block, t)
    if state is None:
        return None
    w, h = block.width, block.height
    if w <= 1e-9 or h <= 1e-9:
        return None
    base_cx, base_cy = block.center
    # ★ 2026-12-04 修（错误2）：rect 反向（TR < BL）不再需要 flip 补偿。
    #   `GetBlockGeometry 0x1CDE4B8` 的 size 只是 quad 顶点顺序反向，anchor 由
    #   `AnchorToWorld` 从**事件自带的屏幕百分比**独立算出，跟 rect 正负无关。
    pos = _move_position(block, t)           # 目标中心（屏幕百分比，y 上）
    # ★ 2026-12-05 修（错误2 真正的根因）：**最后一个 scale/rotate 事件不动中心**。
    #   `UpdateScale 0x1CDE570` 的收尾分支（0x1CDE88C-0x1CDE8BC）：
    #       size = size * event.scale ; ValueTuple(size, **center 原样**)
    #   `UpdateRotation 0x1CDE8EC` 的收尾分支（0x1CDEB9C-0x1CDEBA8）：
    #       angle = event.rotation ; center 原样（旋转交给 set_eulerAngles 0x1CDE334）
    #   锚点只在**事件之间插值**时才用：`center = anchor + ratio*(center-anchor)`
    #   （`UpdateScale` 0x1CDE740-0x1CDE774 / `UpdateRotation` 0x1CDEA90-0x1CDEB90）。
    #   旧实现把静态（单事件/末事件）的旋转也绕锚点转四角，等于把块整体搬走一整屏
    #   —— Petrichor IN 的 330/331 号块就是单 rotate event，实测偏 ~1357 px。
    sx, sy, s_nudges = _scale_state(block, t)
    rot_deg, r_nudges = _rotation_state(block, t)

    cx, cy = base_cx, base_cy
    for ax_pct, ay_pct, rx, ry in s_nudges:            # 缩放插值段：中心被锚点推着走
        cx = ax_pct + (cx - ax_pct) * rx
        cy = ay_pct + (cy - ay_pct) * ry
    for ax_pct, ay_pct, ddeg in r_nudges:              # 旋转插值段：中心绕锚点转
        if not ddeg:
            continue
        rad = math.radians(ddeg)
        cos_d, sin_d = math.cos(rad), math.sin(rad)
        dx_px = (cx - ax_pct) * width
        dy_px = (cy - ay_pct) * height
        cx = ax_pct + (dx_px * cos_d - dy_px * sin_d) / width
        cy = ay_pct + (dx_px * sin_d + dy_px * cos_d) / height

    # 四角 = 中心 + R(θ)·(±size/2)；θ 就是 set_eulerAngles 的绝对角（旋转轴是块自身 pivot=中心）
    theta = math.radians(rot_deg) if rot_deg else 0.0
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    # ★ 2026-12-05 修（噪域 scale=0 的块被整块画成整屏）：官方
    #   `UpdateBlockAnimations` 0x1CDE320 `set_localScale(abs(scaleX), abs(scaleY), 1)`
    #   直接吃 `UpdateScale` 0x1CDE570 的返回值（<=0 的比例已经被它过滤掉，
    #   见 0x1CDE88C-0x1CDE898）；`GetBlockGeometry` 0x1CDE504-0x1CDE558 只拿
    #   **原始 rect 百分比**算 size，scale=0 的轴在这里必须得到 0 宽/高（退化 quad），
    #   而不是"跨度 0 → 空 quad"。
    #   旧实现用 quad 的 bbox 反推 size，scale 恰为 0 时 quad 退化，会被当成
    #   "不可见" 或（配合别处的比例）算错；而且 `_scale_state` 明明已经返回了
    #   sx=0，这里却直接乘出 0 宽 bbox，Ametrine AT 的 #8/#10 减法块就这样在
    #   scale.x=0 的那段时间里整块失效。参考帧里那段（t≈59..61）噪域是**整屏**
    #   的，缺了减法块就只剩"一条条横带"。
    #   官方值由 :func:`_scale_state` 的 SafeDiv 链给出，覆盖事件窗口见
    #   :func:`_scale_override`。
    half_w, half_h = w * sx * 0.5, h * sy * 0.5
    # ★ 2026-12-05 #4（**无 APK 硬证据，默认关闭**）：某轴 scale 恰为 0 时是否直接
    #   判定"不上屏"。按 `GetBlockGeometry` 0x1CDE504-0x1CDE558，size 只由原始 rect
    #   百分比算出、`UpdateScale` 再乘 `abs(scale)`，所以 size=0 时官方 quad 是退化的
    #   （RT 上画不出东西）—— 但 `PreviewElementUpdateControl` / `SetBlockActive` 里
    #   有没有 size==0 的显式判据**还没找到**。CPU 已冻结，这一条默认不生效；
    #   ``PHI_BLOCK_ZERO_SCALE_SKIP=1`` 时才走"返回 None"。两条路在 RT 上应该是同一
    #   结果（退化 quad 也画不进掩码），差别只在调用方拿到 None 还是空 quad。
    if os.environ.get("PHI_BLOCK_ZERO_SCALE_SKIP") == "1" and (half_w <= 1e-9 or half_h <= 1e-9):
        return None
    cen_px, cen_py = cx * width, cy * height
    pts: list[tuple[float, float]] = []
    for ox, oy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        dx_px = ox * half_w * width
        dy_px = oy * half_h * height
        pts.append((cen_px + dx_px * cos_t - dy_px * sin_t,
                    cen_py + dx_px * sin_t + dy_px * cos_t))
    # ★ UpdateMovement 0x1CDEBFC：delta = InterpMove - originalCenter，最后一步整体平移
    if pos is not None:
        dx_px = (pos[0] - base_cx) * width
        dy_px = (pos[1] - base_cy) * height
        pts = [(p[0] + dx_px, p[1] + dy_px) for p in pts]
    # 像素(y 向上) → 行坐标(y 向下)
    pts = [(p[0], height - p[1]) for p in pts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    rect = (min(xs), min(ys), max(xs), max(ys))
    center = ((rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5)
    size = (rect[2] - rect[0], rect[3] - rect[1])
    fill_rgb, fill_a, edge_rgb, edge_a, shine = _visual_for_state(block, state, t)
    shine_phase = (t * SHINE_SPEED) % 1.0 if state == "appear" else 0.0
    return BlockSample(
        block=block, state=state, quad=tuple(pts), rect=rect, center=center,
        size=size, rotation=rot_deg, scale=(sx, sy),
        fill_rgb=fill_rgb, fill_alpha=fill_a,
        edge_rgb=edge_rgb, edge_alpha=edge_a, shine=shine,
        shine_phase=shine_phase,
    )


def block_screen_rect(block: BlockArea, t: float, width: int, height: int
                      ) -> tuple[float, float, float, float] | None:
    """便捷函数：该时刻的屏幕 bbox（像素），非活动返回 None。"""
    sample = sample_block(block, t, width, height)
    return None if sample is None else sample.rect


# ===========================================================================
# 光栅化（CPU numpy + Pillow）
# ===========================================================================
def _clip_line_to_quad(p0, p1, quad):
    """把线段裁剪到凸四边形内（Liang-Barsky）；返回 (a, b) 或 None。"""
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    # 四边形保证逆时针/顺时针一致：用叉积同号判断内部
    area = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        area += x1 * y2 - x2 * y1
    sign = 1.0 if area >= 0 else -1.0
    t0, t1 = 0.0, 1.0
    for i in range(4):
        ax, ay = quad[i]
        bx, by = quad[(i + 1) % 4]
        ex, ey = bx - ax, by - ay
        # 内部要求 sign * cross(edge, p-a) >= 0
        # cross = ex*(py-ay) - ey*(px-ax) -> 对 p=p0+t*d 线性
        c0 = sign * (ex * (y0 - ay) - ey * (x0 - ax))
        c1 = sign * (ex * dy - ey * dx)
        if abs(c1) < 1e-12:
            if c0 < 0.0:
                return None
            continue
        t = -c0 / c1
        if c1 > 0.0:
            if t > t1:
                return None
            if t > t0:
                t0 = t
        else:
            if t < t0:
                return None
            if t < t1:
                t1 = t
    if t1 < t0:
        return None
    return ((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy))


def _render_blocks_at(frame: np.ndarray, chart: Any, t: float,
                      width: int, height: int) -> np.ndarray:
    """在 ``t``（谱面时间）把噪域画到 ``frame`` 上（原地修改）。

    默认走官方 shader 译写的全屏合成路径（``block_field``：
    ``Unlit/BlockCompose`` + ``Unlit/ActiveBlock``）；``PHI_BLOCK_FIELD=0`` 可回到旧的
    PIL 贴图路径做 A/B。
    """
    if os.environ.get("PHI_BLOCK_FIELD", "1") != "0":
        try:
            from . import field as block_field
            return _render_blocks_field(frame, chart, t, width, height, block_field)
        except Exception as exc:                              # noqa: BLE001
            print("[noise] block_field fallback: %s" % exc)
    return _render_blocks_textured(frame, chart, t, width, height)


def block_groups(chart: Any, t: float, width: int, height: int, block_field) -> dict:
    """按官方 RT 语义把该时刻的块分成 9 组（CPU / GPU 共用同一份分组）。"""
    blocks = getattr(chart, "blocks", None) or getattr(chart, "block_areas", None) or []
    groups: dict[str, list[list[tuple[float, float]]]] = {
        "normal": [], "subtract": [], "ready": [],
        "ready_normal": [], "ready_subtract": [],
        "appear_normal": [], "appear_subtract": [],
        "disabled_normal": [], "disabled_subtract": [],
        #: HiddenAfter 淡出中的块：``(quad, weight)``，weight=1→0（见下方注释）。
        "fade_normal": [], "fade_subtract": [],
    }
    if not blocks:
        return groups
    #: 预告窗口：`PreviewBlockControl.UpdateBlockActivation`（0x1CDE038）在
    #: ``enableTime - disabledBlockReadyDuration <= t < enableTime`` 把块切到 readyLayer
    #: （ReadyBlock = add 白扫光）；更早的 appear 只有 disabledLayer（无屏幕颜色）。
    ready_dur = float(getattr(block_field, "READY_SECONDS", 0.5) or 0.5)
    for block in blocks:
        sample = sample_block(block, t, width, height)
        if sample is None:
            continue
        quad = [tuple(p) for p in sample.quad]
        state = sample.state
        if state == "enable":
            groups["subtract" if sample.is_subtract else "normal"].append(quad)
        elif state == "appear":
            # appear 阶段由两台 ready 相机分开渲染（disabledNormalReadyBlockCamera /
            # disabledSubtractReadyBlockCamera），所以按 isSubtract 再拆一路；
            # "ready" 保留给只需并集的调用方。只有在 enableTime 前 ready_dur 秒内才进
            # readyLayer；更早的 appear 块由 disabled 相机渲染（只进 0xE8 掩码）。
            in_ready = 0.0 <= (block.enable_time - t) <= ready_dur
            if in_ready:
                groups["ready"].append(quad)
                groups["ready_subtract" if sample.is_subtract
                       else "ready_normal"].append(quad)
            else:
                groups["appear_subtract" if sample.is_subtract
                       else "appear_normal"].append(quad)
        else:
            # ★ 2026-12-06 18:5x 实机确认，推翻上一版：**失效噪域不淡出、也不缓动**。
            #   实机行为：
            #     * `disable_time` 一到，生效噪域**瞬间**切成失效态（没有颜色插值/缓动）；
            #     * 失效态**原样保持**（形状/颜色/可见性都不再变）直到 `disappear_time`
            #       才被删除；
            #     * 所以 [disable, disappear) 里看到的是**非活跃（失效）噪域**，
            #       不是"活动噪域在渐隐"。
            #   APK 侧对应 `PreviewBlockControl.UpdateBlockActivation` 的 `w20`：
            #   `(now < enableTime) || (now >= disableTime)` ⇒ 一旦 disable 就换到
            #   disabledLayer（DisabledBlock 材质），`w21 = appear<=now<disappear`
            #   只负责"还画不画"，中间没有任何 lerp。
            #   旧实现的 `fade_normal/fade_subtract`（按 0.27 s 权重颜色 lerp）是自造行为，
            #   默认关闭；`PHI_BLOCK_FADE=1` 可退回旧的淡出（A/B 用）。
            if os.environ.get("PHI_BLOCK_FADE", "0") == "1":
                _span = float(os.environ.get("PHI_BLOCK_SHOW_DUR", "0.27") or 0.27)
                _gap = float(block.disappear_time) - float(block.disable_time)
                if _gap > 1e-6:
                    _span = min(_span, _gap)
                if _span > 1e-6:
                    _w = 1.0 - (t - float(block.disable_time)) / _span
                    _w = 0.0 if _w < 0.0 else (1.0 if _w > 1.0 else _w)
                else:
                    _w = 0.0
                if _w > 1e-4:
                    groups["fade_subtract" if sample.is_subtract
                           else "fade_normal"].append((quad, _w))
            else:
                # 失效态 = disabledLayer（平涂淡红 + 星屑），与 appear 同一层、无权重。
                groups["disabled_subtract" if sample.is_subtract
                       else "disabled_normal"].append(quad)
    return groups


def _render_blocks_field(frame: np.ndarray, chart: Any, t: float,
                         width: int, height: int, block_field) -> np.ndarray:
    """按官方 RT 语义把块集合分组，交给 ``block_field`` 全屏合成。"""
    groups = block_groups(chart, t, width, height, block_field)
    if not any(groups.values()):
        return frame
    if __import__("os").environ.get("PHI_DBG_NOISE"):
        print("[dbg-noise] t=%.2f counts=%s frameMean=%s" % (
            t, {k: len(v) for k, v in groups.items()},
            frame.reshape(-1, 3).mean(0).round(1)))
        out = block_field.apply_block_field(frame, t, groups)
        print("[dbg-noise] after=%s" % (out.reshape(-1, 3).mean(0).round(1),))
        frame[...] = out
        return frame
    # renderer 调用方忽略返回值（旧路径是原地修改），因此这里写回原数组
    frame[...] = block_field.apply_block_field(frame, t, groups)
    return frame


def _render_blocks_v1(frame: np.ndarray, chart: Any, t: float,
                      width: int, height: int) -> np.ndarray:
    """v1 平涂光栅化（保留给 ``audit/_blocks/_legacy_block_area.py`` 做 A/B 基准）。"""
    blocks = getattr(chart, "blocks", None) or getattr(chart, "block_areas", None) or []
    if not blocks:
        return frame
    samples: list[BlockSample] = []
    for block in blocks:
        sample = sample_block(block, t, width, height)
        if sample is not None:
            samples.append(sample)
    if not samples:
        return frame
    normals = [s for s in samples if not s.is_subtract]
    subtracts = [s for s in samples if s.is_subtract]
    if not normals:
        # 只有减法块：没有噪域可抠，等价于无操作
        return frame

    # 所有 quad 的并集 bbox（限制在画面内），只对这块区域做 PIL 往返
    clipped: list[tuple[int, int, int, int]] = []
    for sample in samples:
        box = sample.bbox_intersect(width, height)
        if box is not None:
            clipped.append(box)
    if not clipped:
        return frame
    x0 = min(b[0] for b in clipped)
    y0 = min(b[1] for b in clipped)
    x1 = max(b[2] for b in clipped)
    y1 = max(b[3] for b in clipped)
    sub = frame[y0:y1, x0:x1]
    im = Image.fromarray(sub)
    orig = im.copy() if subtracts else None
    draw = ImageDraw.Draw(im, "RGBA")
    for sample in normals:
        pts = [(p[0] - x0, p[1] - y0) for p in sample.quad]
        if sample.fill_alpha > 0.004:
            draw.polygon(pts, fill=(sample.fill_rgb[0], sample.fill_rgb[1],
                                    sample.fill_rgb[2],
                                    int(round(sample.fill_alpha * 255))))
        if sample.edge_alpha > 0.004:
            edge_px = max(1, int(round(EDGE_WIDTH_PX * height / 1080.0)))
            draw.line(pts + [pts[0]],
                      fill=(sample.edge_rgb[0], sample.edge_rgb[1], sample.edge_rgb[2],
                            int(round(sample.edge_alpha * 255))),
                      width=edge_px, joint="curve")
        if sample.shine > 0.002:
            _draw_shine(draw, sample, x0, y0, width, height)
    if subtracts:
        # 先保存画之前的像素，再把 subtract 块区域还原（= normal - subtract）
        mask = Image.new("L", im.size, 0)
        mdraw = ImageDraw.Draw(mask)
        for sample in subtracts:
            pts = [(p[0] - x0, p[1] - y0) for p in sample.quad]
            mdraw.polygon(pts, fill=255)
        im.paste(orig, (0, 0), mask)
    frame[y0:y1, x0:x1] = np.asarray(im)
    return frame


def _draw_shine(draw: ImageDraw.ImageDraw, sample: BlockSample,
                ox: float, oy: float, width: int, height: int) -> None:
    """画 appear 阶段的白色高光带（斜穿方块的亮带）。"""
    rect = sample.rect
    w = max(1.0, rect[2] - rect[0])
    h = max(1.0, rect[3] - rect[1])
    # 用时间在方块内部的 y 方向扫过；37.9 是 _ShineSpeed（每秒周期数）
    phase = sample.shine_phase
    cy = rect[1] + h * phase
    p0 = (rect[0] - w * 0.1, cy - SHINE_SLOPE * w * 0.5)
    p1 = (rect[2] + w * 0.1, cy + SHINE_SLOPE * w * 0.5)
    clipped = _clip_line_to_quad(p0, p1, sample.quad)
    if clipped is None:
        return
    (ax, ay), (bx, by) = clipped
    line_w = max(1, int(round(SHINE_WIDTH * h)))
    alpha = int(round(max(0.0, min(1.0, sample.shine)) * 255))
    if alpha <= 0:
        return
    draw.line([(ax - ox, ay - oy), (bx - ox, by - oy)],
              fill=(SHINE_COLOR[0], SHINE_COLOR[1], SHINE_COLOR[2], alpha),
              width=line_w)


# ===========================================================================
# v2 光栅化：按 bbox 处理 + 块纹理缓存 + affine 采样 + 遮罩减法
#
# 旧版把整帧 ``Image.fromarray`` 再 ``np.asarray`` 回来（1080p 固定 ~8 ms），
# 且每个方块用 PIL 多边形现场画。v2 改成：
#   * 只对**所有活动块 bbox 的交集外接矩形**做处理（小图块不再全屏 pass）；
#   * 块纹理（填充 + BlockNoise1 噪波 + 官方描边）按 (state, w, h, 时间桶) 缓存；
#   * 纹理画到帧上时先映射到一块**共享 RGBA scratch**（Pillow 的 map_buffer 可写，
#     见 ``_get_scratch``），RGB→RGBA 用逐通道 numpy 拷贝，避免全帧 PIL 往返；
#   * 旋转块用 ``Image.transform(AFFINE, BICUBIC)`` 做仿射采样（自带抗锯齿）；
#   * subtract 块先生成 scratch 尺寸的 inverse mask，所有普通块 paste 时乘上它，
#     等价于 normal - subtract（不再需要备份/还原原像素）。
# ===========================================================================
#: 贴图目录：默认仓库内 ``assets/block``，可用环境变量 ``NOISEFIELD_ASSETS`` 覆盖
#: （想换成自己从 APK 导出的图时不用改代码）。
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_DIR = os.path.abspath(os.environ.get(
    "NOISEFIELD_ASSETS", os.path.join(_REPO_ROOT, "assets", "block")))
_NOISE_PATH_CANDIDATES = (
    os.path.join(ASSET_DIR, "BlockNoise1.png"),
    os.path.join(ASSET_DIR, "BlockNoise1_r8.png"),
    os.path.join(ASSET_DIR, "block_noise_1.png"),
)
#: 噪波强度（把 BlockNoise1 的灰度乘到纯红上；enable 强、disable 弱）
NOISE_STRENGTH = {"enable": 0.42, "disable": 0.16, "appear": 0.0}
#: 噪波演化时间桶（秒）——同一桶内纹理完全一致，保证确定性与缓存命中
NOISE_BUCKET_SEC = 0.05
#: 噪波贴图在屏幕上的平铺尺寸（px）；256² 原图缩到 192² 再平铺，保留颗粒
NOISE_TILE_PX = 128
#: 每个块纹理缓存预算（像素数；RGBA 4 B/px）
_TILE_BUDGET_PIXELS = 24_000_000
_SCRATCH_BUDGET = 3
_BBOX_PAD = 4

_NOISE_SRC: Image.Image | None = None
_NOISE_LOCK = threading.Lock()
_TILE_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_TILE_CACHE_PIXELS = 0
_TILE_LOCK = threading.RLock()
_SCRATCH_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_SCRATCH_LOCK = threading.RLock()
_XFORM_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_XFORM_BUDGET_PIXELS = 12_000_000
_INDEX_GRID_CACHE: "collections.OrderedDict[tuple, np.ndarray]" = collections.OrderedDict()
_INDEX_GRID_LOCK = threading.RLock()


def _index_grid(h: int, w: int) -> np.ndarray:
    """``np.arange(h*w)`` 的缓存（用 ``grid[mask]`` 取可见像素比 flatnonzero 快）。"""
    key = (int(h), int(w))
    with _INDEX_GRID_LOCK:
        hit = _INDEX_GRID_CACHE.get(key)
        if hit is not None:
            _INDEX_GRID_CACHE.move_to_end(key)
            return hit
        arr = np.arange(int(h) * int(w), dtype=np.int32).reshape(int(h), int(w))
        _INDEX_GRID_CACHE[key] = arr
        while len(_INDEX_GRID_CACHE) > 2:
            _INDEX_GRID_CACHE.popitem(last=False)
        return arr


def _noise_source() -> Image.Image | None:
    """官方 ``BlockNoise1``（256²，转 L）；缺失时用固定种子的程序化噪波。"""
    global _NOISE_SRC
    if _NOISE_SRC is not None:
        return _NOISE_SRC
    with _NOISE_LOCK:
        if _NOISE_SRC is not None:
            return _NOISE_SRC
        for path in _NOISE_PATH_CANDIDATES:
            if not os.path.isfile(path):
                continue
            try:
                with Image.open(path) as im:
                    _NOISE_SRC = im.convert("L").copy()
                break
            except Exception:                              # noqa: BLE001 - 贴图损坏就退回程序化
                continue
        if _NOISE_SRC is None:
            rng = np.random.default_rng(0x5EED)
            _NOISE_SRC = Image.fromarray(rng.integers(0, 256, (256, 256), dtype=np.uint8), "L")
            _NOISE_SRC.info["procedural"] = True
        return _NOISE_SRC


def _tile_time(t: float) -> float:
    """纹理内容用的量化时间（噪波演化很慢，1/8 s 桶足够且保证确定性）。"""
    return math.floor(float(t) / NOISE_BUCKET_SEC) * NOISE_BUCKET_SEC


def _noise_at(w: int, h: int, t_bucket: float) -> Image.Image | None:
    """Sample the block noise map over the whole block (coarse grain).

    Reference ``audit/_ref/ametrine_confirm_t0059.png`` shows grains of ~2-4 px
    at 720p on a block roughly 1000 px wide, i.e. the 1024² ``BlockNoise1`` map
    is stretched across the block.  Tiling it every 128 px produced an
    unnaturally fine "TV snow" pattern, so plain stretch it is.
    """
    src = _noise_source()
    if src is None:
        return None
    w = max(1, int(w))
    h = max(1, int(h))
    dx = int(t_bucket * NOISE_EVO_SPEED * 256.0) % 256
    dy = int(t_bucket * NOISE_EVO_SPEED * 113.0) % 256
    if dx or dy:
        src = ImageChops.offset(src, dx, dy)
    return src.resize((w, h), Image.BILINEAR)


def _tile_visual(state: str, red_layer: bool = False) -> tuple:
    """块纹理用的 (fill_rgb, fill_alpha, edge_rgb, edge_alpha)。

    ``red_layer=True``：这块是**红噪域主体**（官方 BlockCompose 的 subtract 层）。
    实机参考（audit/_ref/msg_aligned/full_t0114.60.png）里这层的红色更深、更饱和
    （mean RGB ≈ (111,39,34)，R 约为 G/B 的 3 倍），和"窗口块"的淡红不同。
    """
    if red_layer:
        if state == "enable":
            return (RED_LAYER_FILL_RGB, RED_LAYER_FILL_ALPHA,
                    RED_LAYER_EDGE_RGB, RED_LAYER_EDGE_ALPHA)
        return (RED_LAYER_DISABLE_RGB, RED_LAYER_DISABLE_ALPHA,
                RED_LAYER_EDGE_RGB, RED_LAYER_EDGE_ALPHA * 0.5)
    if state == "enable":
        return (ENABLE_FILL_RGB, ENABLE_FILL_ALPHA, ENABLE_EDGE_RGB, ENABLE_EDGE_ALPHA)
    # appear / disable 都是 DisabledBlock 配色（appear 的白光带在贴图外单独画）
    return (DISABLE_FILL_RGB, DISABLE_FILL_ALPHA, DISABLE_EDGE_RGB, DISABLE_EDGE_ALPHA)


def _make_tile(state: str, w: int, h: int, edge_px: int,
               t_bucket: float, red_layer: bool = False
               ) -> tuple[Image.Image, Image.Image]:
    """Build one block tile matching the in-game look.

    Reference frames (Ametrine AT, ``audit/_ref/ametrine_confirm_t0059.png``) show
    the noise field as a **soft, grainy, desaturated red** patch: the fill is
    modulated by animated per-pixel noise (light speckles + darker grain), the
    border is a blurred rim instead of a hard line, and there is no bright
    3-px outline in the ``enable`` state.  The official material colours
    (``_FillColor``/``_EdgeColor`` from docs §15c) stay the base values.
    """
    fill_rgb, fill_alpha, edge_rgb, edge_alpha = _tile_visual(state, red_layer)
    w = max(1, int(w))
    h = max(1, int(h))

    base = np.empty((h, w, 3), np.float32)
    base[:, :, 0] = fill_rgb[0]
    base[:, :, 1] = fill_rgb[1]
    base[:, :, 2] = fill_rgb[2]

    noise = _noise_at(w, h, t_bucket)
    if noise is None:
        grain = np.full((h, w), 0.5, np.float32)
    else:
        grain = np.asarray(noise, dtype=np.float32) / 255.0

    # per-pixel brightness modulation (the visible grain)
    bright = 0.62 + 0.70 * grain
    rgb = base * bright[:, :, None]
    # light speckles: a few percent of the grains bloom towards pinkish white
    speck = np.clip((grain - 0.82) / 0.18, 0.0, 1.0)[:, :, None] * 0.55
    rgb = rgb * (1.0 - speck) + np.array([255.0, 214.0, 206.0], np.float32) * speck

    # alpha follows the grain a little so the field looks "alive"
    alpha = np.clip(fill_alpha * (0.96 + 0.20 * grain), 0.0, 1.0)

    # 实机参考帧里红块内部有亮"火花"颗粒；先只加这个（整块撕裂形状暂不做，
    # 阈值一开会把大面积块直接抠空，反而离实机更远）。
    sparks = grain > 0.975
    if bool(sparks.any()):
        rgb[sparks] = np.array([255.0, 176.0, 128.0], np.float32)
        alpha[sparks] = np.maximum(alpha[sparks], 0.85)

    # 实机参考帧（audit/_ref/desu_confirm_t0066 / full_t0114.60）：红霧场边缘是
    # 被噪声撕开的碎边、内部散着白色雪花点。用 BlockNoise1 做 alpha
    # 阈值（低于阈值的区域被拟掉），高值处加亮旑。
    torn_src = _noise_at(max(2, w // 3), max(2, h // 3), t_bucket * 0.5)
    if torn_src is not None:
        tshape = np.asarray(torn_src.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
        edge = 0.12
        level = 0.10
        cut = np.clip((tshape - (level - edge)) / (2.0 * edge), 0.0, 1.0)
        cut = cut * cut * (3.0 - 2.0 * cut)
        alpha *= (0.62 + 0.38 * cut)
        sparks = tshape > 0.94
        if bool(sparks.any()):
            rgb[sparks] = np.array([255.0, 236.0, 230.0], np.float32)
            alpha[sparks] = np.maximum(alpha[sparks], 0.9)

    # soft border: alpha ramps up over ~3 px, rim slightly darker
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    dist = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    soft = np.clip(dist / 3.0, 0.0, 1.0)
    alpha *= (0.35 + 0.65 * soft)
    rgb *= (0.86 + 0.14 * np.clip(dist / 6.0, 0.0, 1.0))[:, :, None]

    # fade the outer rim towards the official edge colour (this is the "glow"
    # that reads as a soft red halo over the playfield)
    rim = np.clip(1.0 - dist / max(1.0, float(edge_px) + 2.0), 0.0, 1.0)
    rim_a = (rim * edge_alpha * 0.55)[:, :, None]
    rgb = rgb * (1.0 - rim_a) + np.array(edge_rgb, np.float32) * rim_a

    rgb_img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    alpha_img = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), "L")
    # the game blocks are visibly blurred at the border
    rgb_img = rgb_img.filter(ImageFilter.GaussianBlur(1.1))
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(1.1))
    return rgb_img, alpha_img


def _get_tile(state: str, w: int, h: int, edge_px: int,
              t_bucket: float, red_layer: bool = False
              ) -> tuple[Image.Image, Image.Image, np.ndarray, np.ndarray]:
    global _TILE_CACHE_PIXELS
    t_key = 0.0 if state == "appear" else t_bucket
    key = (state, int(w), int(h), int(edge_px), round(float(t_key), 3), bool(red_layer))
    with _TILE_LOCK:
        hit = _TILE_CACHE.get(key)
        if hit is not None:
            _TILE_CACHE.move_to_end(key)
            return hit
        rgb, alpha = _make_tile(state, w, h, edge_px, t_bucket, red_layer)
        rgb_np = np.asarray(rgb)
        alpha_np = np.asarray(alpha)
        item = (rgb, alpha, rgb_np, alpha_np)
        pixels = max(1, int(w) * int(h))
        _TILE_CACHE[key] = item
        _TILE_CACHE_PIXELS += pixels
        while _TILE_CACHE_PIXELS > _TILE_BUDGET_PIXELS and len(_TILE_CACHE) > 1:
            _old_key, (old_rgb, _old_a, _old_rn, _old_an) = _TILE_CACHE.popitem(last=False)
            _TILE_CACHE_PIXELS -= max(1, old_rgb.width * old_rgb.height)
        return item


def _get_scratch(w: int, h: int) -> tuple[np.ndarray, Image.Image]:
    """拿一块 numpy RGBA scratch + 可写 PIL 视图（Pillow map_buffer 零拷贝）。"""
    global _SCRATCH_CACHE
    key = (int(w), int(h))
    with _SCRATCH_LOCK:
        hit = _SCRATCH_CACHE.get(key)
        if hit is not None:
            _SCRATCH_CACHE.move_to_end(key)
            return hit
        arr = np.empty((int(h), int(w), 4), np.uint8)
        im = Image.frombuffer("RGBA", (int(w), int(h)), arr, "raw", "RGBA", 0, 1)
        im.readonly = 0
        im.load()
        _SCRATCH_CACHE[key] = (arr, im)
        while len(_SCRATCH_CACHE) > _SCRATCH_BUDGET:
            _SCRATCH_CACHE.popitem(last=False)
        return arr, im


def _copy_frame_to_scratch(scratch: np.ndarray, sub: np.ndarray) -> None:
    # 逐通道复制比 ``scratch[..., :3] = sub`` 快约 2 倍（避免 4 字节步长写 3 字节）
    scratch[..., 0] = sub[..., 0]
    scratch[..., 1] = sub[..., 1]
    scratch[..., 2] = sub[..., 2]
    scratch[..., 3] = 255


def _copy_scratch_to_frame(sub: np.ndarray, scratch: np.ndarray) -> None:
    sub[..., 0] = scratch[..., 0]
    sub[..., 1] = scratch[..., 1]
    sub[..., 2] = scratch[..., 2]


def _build_inv_subtract_mask(subtracts: list[BlockSample], w: int, h: int,
                             ox: int, oy: int):
    """scratch 尺寸的 ``255 - subtract`` 遮罩（PIL L 视图 + 其 numpy buffer）。"""
    arr = np.full((int(h), int(w)), 255, np.uint8)
    mask = Image.frombuffer("L", (int(w), int(h)), arr, "raw", "L", 0, 1)
    mask.readonly = 0
    mask.load()
    draw = ImageDraw.Draw(mask)
    for sample in subtracts:
        pts = [(p[0] - ox, p[1] - oy) for p in sample.quad]
        draw.polygon(pts, fill=0)
    return mask, arr


def _paste_axis(im: Image.Image, rgb: Image.Image, alpha: Image.Image,
                pos: tuple[int, int], inv_mask: Image.Image | None) -> None:
    if inv_mask is None:
        # 无 subtract：PIL 自己会裁掉越界部分，不用 crop，省一次全屏拷贝
        im.paste(rgb, pos, alpha)
        return
    bw, bh = im.size
    tw, th = rgb.size
    vx0 = max(0, pos[0])
    vy0 = max(0, pos[1])
    vx1 = min(bw, pos[0] + tw)
    vy1 = min(bh, pos[1] + th)
    if vx1 <= vx0 or vy1 <= vy0:
        return
    crop = (vx0 - pos[0], vy0 - pos[1], vx1 - pos[0], vy1 - pos[1])
    src = rgb.crop(crop)
    m = alpha.crop(crop)
    m = ImageChops.multiply(m, inv_mask.crop((vx0, vy0, vx1, vy1)))
    im.paste(src, (vx0, vy0), m)


def _affine_coeffs(sample: BlockSample, rgb_size: tuple[int, int],
                   abs_x0: int, abs_y0: int) -> tuple[float, ...] | None:
    """输出像素（绝对坐标）-> 纹理像素 的逆向仿射系数。

    ``sample.quad`` 的像素顺序是 [左下, 右下, 右上, 左上]；纹理的
    (0,0)/(tw,0)/(0,th) 对应左上/右上/左下，所以这里取 quad[3]/quad[2]/quad[0]。
    """
    q = sample.quad
    p0 = q[3]                      # 左上
    e1x, e1y = q[2][0] - p0[0], q[2][1] - p0[1]   # 上边 = +u
    e2x, e2y = q[0][0] - p0[0], q[0][1] - p0[1]   # 左边 = +v
    tw, th = rgb_size
    ax, ay = e1x / tw, e1y / tw
    bx, by = e2x / th, e2y / th
    det = ax * by - ay * bx
    if abs(det) < 1e-9:
        return None
    ia, ib = by / det, -bx / det
    ic, id_ = -ay / det, ax / det
    # u = ia*(x-p0x)+ib*(y-p0y), v = ic*(x-p0x)+id_*(y-p0y)
    c = ia * (abs_x0 - p0[0]) + ib * (abs_y0 - p0[1])
    f = ic * (abs_x0 - p0[0]) + id_ * (abs_y0 - p0[1])
    return (ia, ib, c, ic, id_, f)


def _xform_key(sample: BlockSample, rgb_size: tuple[int, int],
               abs_box: tuple[int, int, int, int]) -> tuple:
    q = sample.quad
    return (rgb_size, round(math.degrees(math.atan2(q[2][1] - q[3][1],
                                                    q[2][0] - q[3][0])) * 4.0),
            abs_box)


def _paste_affine(im: Image.Image, rgb: Image.Image, alpha: Image.Image,
                  sample: BlockSample, ox: int, oy: int,
                  inv_mask: Image.Image | None) -> None:
    bw, bh = im.size
    q = sample.quad
    abs_x0 = max(0, int(math.floor(min(p[0] for p in q))) - 1)
    abs_y0 = max(0, int(math.floor(min(p[1] for p in q))) - 1)
    abs_x1 = min(bw + ox, int(math.ceil(max(p[0] for p in q))) + 2)
    abs_y1 = min(bh + oy, int(math.ceil(max(p[1] for p in q))) + 2)
    vx0 = max(0, abs_x0 - ox)
    vy0 = max(0, abs_y0 - oy)
    vx1 = min(bw, abs_x1 - ox)
    vy1 = min(bh, abs_y1 - oy)
    if vx1 <= vx0 or vy1 <= vy0:
        return
    coeffs = _affine_coeffs(sample, rgb.size, vx0 + ox, vy0 + oy)
    if coeffs is None:
        return
    size = (vx1 - vx0, vy1 - vy0)
    key = _xform_key(sample, rgb.size, (vx0, vy0, vx1, vy1))
    with _TILE_LOCK:
        hit = _XFORM_CACHE.get(key)
    if hit is not None:
        rgb_t, a_t = hit
    else:
        rgb_t = rgb.transform(size, Image.AFFINE, coeffs, resample=Image.BICUBIC)
        a_t = alpha.transform(size, Image.AFFINE, coeffs, resample=Image.BICUBIC)
        with _TILE_LOCK:
            _XFORM_CACHE[key] = (rgb_t, a_t)
            while sum(im_.width * im_.height for im_, _ in _XFORM_CACHE.values()) > _XFORM_BUDGET_PIXELS and len(_XFORM_CACHE) > 1:
                _XFORM_CACHE.popitem(last=False)
    m = a_t
    if inv_mask is not None:
        m = ImageChops.multiply(m, inv_mask.crop((vx0, vy0, vx1, vy1)))
    im.paste(rgb_t, (vx0, vy0), m)


def _paste_sample(im: Image.Image, rgb: Image.Image, alpha: Image.Image,
                  sample: BlockSample, ox: int, oy: int,
                  inv_mask: Image.Image | None) -> None:
    q = sample.quad
    # quad = [左下, 右下, 右上, 左上]（像素坐标），纹理显示时以左上为原点
    q_tl = q[3]
    dx = q[2][0] - q_tl[0]
    dy = q[2][1] - q_tl[1]
    if abs(dy) <= 0.25 and dx > 0.0:
        _paste_axis(im, rgb, alpha, (int(round(q_tl[0])) - ox,
                                     int(round(q_tl[1])) - oy), inv_mask)
    else:
        _paste_affine(im, rgb, alpha, sample, ox, oy, inv_mask)


def _paste_shine(im: Image.Image, sample: BlockSample, ox: int, oy: int) -> None:
    """appear 的 ReadyBlock 白色高光带：沿块的长轴方向扫过。"""
    if sample.shine <= 0.002:
        return
    q = sample.quad
    bw, bh = im.size
    abs_x0 = max(0, int(math.floor(min(p[0] for p in q))))
    abs_y0 = max(0, int(math.floor(min(p[1] for p in q))))
    abs_x1 = min(bw + ox, int(math.ceil(max(p[0] for p in q))) + 1)
    abs_y1 = min(bh + oy, int(math.ceil(max(p[1] for p in q))) + 1)
    vx0 = max(0, abs_x0 - ox)
    vy0 = max(0, abs_y0 - oy)
    vx1 = min(bw, abs_x1 - ox)
    vy1 = min(bh, abs_y1 - oy)
    if vx1 <= vx0 or vy1 <= vy0:
        return
    # 面积小的块用 2x 超采样做抗锯齿；大块 1x（带子本身是软光带）
    ss = 2 if (vx1 - vx0) * (vy1 - vy0) <= 700_000 else 1
    w = (vx1 - vx0) * ss
    h = (vy1 - vy0) * ss
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    q_tl, q_tr, q_bl = q[3], q[2], q[0]
    e1x, e1y = q_tr[0] - q_tl[0], q_tr[1] - q_tl[1]
    e2x, e2y = q_bl[0] - q_tl[0], q_bl[1] - q_tl[1]
    p0x = q_tl[0] - (vx0 + ox)
    p0y = q_tl[1] - (vy0 + oy)
    phase = sample.shine_phase
    half = SHINE_WIDTH * 0.5
    v0 = phase - half
    v1 = phase + half
    slope = SHINE_SLOPE

    def pt(u, v):
        return ((p0x + u * e1x + v * e2x) * ss,
                (p0y + u * e1y + v * e2y) * ss)

    poly = [pt(0.0, v0 - slope * 0.5), pt(1.0, v0 + slope * 0.5),
            pt(1.0, v1 + slope * 0.5), pt(0.0, v1 - slope * 0.5)]
    draw.polygon(poly, fill=255)
    if ss != 1:
        mask = mask.resize((vx1 - vx0, vy1 - vy0), Image.LANCZOS)
    alpha = int(round(max(0.0, min(1.0, sample.shine)) * 255.0))
    if alpha <= 0:
        return
    m = mask.point(lambda v: (v * alpha) // 255)
    bbox = m.getbbox()
    if bbox is None:
        return
    solid = Image.new("RGB", (bbox[2] - bbox[0], bbox[3] - bbox[1]), SHINE_COLOR)
    im.paste(solid, (vx0 + bbox[0], vy0 + bbox[1]), m.crop(bbox))


def _boxes_overlap(a: tuple, b: tuple) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _poly_signed_area(poly: list[tuple[float, float]]) -> float:
    area = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return area


def _clip_halfplane(poly: list[tuple[float, float]],
                    ax: float, ay: float, bx: float, by: float,
                    sign: float) -> list[tuple[float, float]]:
    """保留 ``sign * cross(b-a, p-a) >= 0`` 的部分（Sutherland-Hodgman）。"""
    out: list[tuple[float, float]] = []
    ex, ey = bx - ax, by - ay
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        cp = sign * (ex * (p[1] - ay) - ey * (p[0] - ax))
        cq = sign * (ex * (q[1] - ay) - ey * (q[0] - ax))
        pin = cp >= 0.0
        qin = cq >= 0.0
        if pin:
            out.append(p)
        if pin != qin:
            denom = cp - cq
            if abs(denom) > 1e-12:
                t = cp / denom
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _poly_difference(poly: list[tuple[float, float]],
                     cut: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """凸多边形 ``poly`` 减去凸多边形 ``cut``（返回凸块列表）。"""
    parts: list[list[tuple[float, float]]] = []
    rem = list(poly)
    sign = 1.0 if _poly_signed_area(cut) >= 0.0 else -1.0
    n = len(cut)
    for i in range(n):
        ax, ay = cut[i]
        bx, by = cut[(i + 1) % n]
        outside = _clip_halfplane(rem, ax, ay, bx, by, -sign)
        if len(outside) >= 3:
            parts.append(outside)
        rem = _clip_halfplane(rem, ax, ay, bx, by, sign)
        if len(rem) < 3:
            break
    return parts


def _composite_mask_axis(frame: np.ndarray, mask_np: np.ndarray,
                         bx0: int, by0: int, qx: int, qy: int,
                         rgb_np: np.ndarray, alpha_np: np.ndarray,
                         state: str) -> None:
    """把轴对齐块纹理按 ``mask_np``（bbox 坐标 0/255）混合进 frame。"""
    bh, bw = mask_np.shape
    sub = frame[by0:by0 + bh, bx0:bx0 + bw]
    grid = _index_grid(bh, bw)
    local = grid.reshape(-1)[mask_np.ravel() != 0]
    if local.size == 0:
        return
    yy, xx = np.divmod(local, bw)
    abs_x = bx0 + xx
    abs_y = by0 + yy
    tw = rgb_np.shape[1]
    th = rgb_np.shape[0]
    tx = np.clip(abs_x - qx, 0, tw - 1)
    ty = np.clip(abs_y - qy, 0, th - 1)
    flat = ty * tw + tx
    src = rgb_np.reshape(-1, 3)[flat]
    a = alpha_np.ravel()[flat].astype(np.uint16)
    dst = sub[yy, xx].astype(np.uint16)
    a0 = int(round(_tile_visual(state)[1] * 255.0))
    out = (dst * (255 - a0) + src.astype(np.uint16) * a0 + 127) // 255
    edge = a != a0
    if edge.any():
        ae = a[edge][:, None]
        out[edge] = (dst[edge] * (255 - ae)
                     + src[edge].astype(np.uint16) * ae + 127) // 255
    sub[yy, xx] = out.astype(np.uint8)


def _composite_polygon_axis(frame: np.ndarray, poly: list[tuple[float, float]],
                            qx: int, qy: int, rgb_np: np.ndarray,
                            alpha_np: np.ndarray, state: str,
                            width: int, height: int) -> None:
    """把轴对齐块纹理按凸多边形 ``poly`` 混合进 frame（逐行扫描，只碰可见像素）。"""
    ymin = max(0, int(math.ceil(min(p[1] for p in poly))))
    ymax = min(height, int(math.ceil(max(p[1] for p in poly))))
    if ymax <= ymin:
        return
    h = ymax - ymin
    ys = np.arange(ymin, ymax, dtype=np.float64) + 0.5
    xmin = np.full(h, np.inf)
    xmax = np.full(h, -np.inf)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if abs(y2 - y1) < 1e-9:
            continue
        lo, hi = (y1, y2) if y1 < y2 else (y2, y1)
        sel = (ys >= lo) & (ys < hi)
        if not sel.any():
            continue
        t = (ys[sel] - y1) / (y2 - y1)
        x = x1 + t * (x2 - x1)
        xmin[sel] = np.minimum(xmin[sel], x)
        xmax[sel] = np.maximum(xmax[sel], x)
    valid = xmin <= xmax
    if not valid.any():
        return
    xl = np.ceil(xmin - 0.5).astype(np.int32)
    xr = np.ceil(xmax - 0.5).astype(np.int32)
    xl = np.maximum(xl, 0)
    xr = np.minimum(xr, width)
    counts = np.maximum(0, xr - xl)
    counts[~valid] = 0
    total = int(counts.sum())
    if total <= 0:
        return
    rows = np.repeat(np.arange(ymin, ymax, dtype=np.int32), counts)
    starts = np.repeat(xl, counts)
    offsets = np.arange(total, dtype=np.int32) - np.repeat(np.cumsum(counts) - counts, counts)
    cols = starts + offsets
    tw, th = rgb_np.shape[1], rgb_np.shape[0]
    tx = np.clip(cols - qx, 0, tw - 1)
    ty = np.clip(rows - qy, 0, th - 1)
    flat = ty * tw + tx
    src = rgb_np.reshape(-1, 3)[flat]
    a = alpha_np.ravel()[flat].astype(np.uint16)
    dst = frame[rows, cols].astype(np.uint16)
    a0 = int(round(_tile_visual(state)[1] * 255.0))
    out = (dst * (255 - a0) + src.astype(np.uint16) * a0 + 127) // 255
    edge = a != a0
    if edge.any():
        ae = a[edge][:, None]
        out[edge] = (dst[edge] * (255 - ae)
                     + src[edge].astype(np.uint16) * ae + 127) // 255
    frame[rows, cols] = out.astype(np.uint8)


def _render_axis_difference(frame: np.ndarray, normals: list[BlockSample],
                            subtract: BlockSample, t: float, height: int,
                            width: int) -> bool:
    """单个 subtract 时，按“normal 矩形 − subtract 四边形”的可见多边形逐块绘制。

    只处理可见多边形 bbox 内的像素（Desultory t=25.6 这种只剩四角的情况，
    不再扫整屏）。可见多边形先用 L mask 栅格化，再用 numpy 只混合 mask 内像素。
    """
    cut = [(p[0], p[1]) for p in subtract.quad]
    edge_px = max(1, int(round(EDGE_WIDTH_PX * height / 1080.0)))
    t_bucket = _tile_time(t)
    done = False
    for sample in normals:
        q = sample.quad
        q_tl, q_tr, q_br, q_bl = q[3], q[2], q[1], q[0]
        rect = [(q_tl[0], q_tl[1]), (q_tr[0], q_tr[1]),
                (q_br[0], q_br[1]), (q_bl[0], q_bl[1])]
        parts = _poly_difference(rect, cut)
        if not parts:
            continue
        tw = max(1, int(round(math.hypot(q_tr[0] - q_tl[0], q_tr[1] - q_tl[1]))))
        th = max(1, int(round(math.hypot(q_bl[0] - q_tl[0], q_bl[1] - q_tl[1]))))
        _rgb, _alpha, rgb_np, alpha_np = _get_tile(sample.state, tw, th, edge_px, t_bucket)
        qx = int(round(q_tl[0]))
        qy = int(round(q_tl[1]))
        for part in parts:
            bx0 = max(0, int(math.floor(min(p[0] for p in part))) - 1)
            by0 = max(0, int(math.floor(min(p[1] for p in part))) - 1)
            bx1 = min(width, int(math.ceil(max(p[0] for p in part))) + 2)
            by1 = min(height, int(math.ceil(max(p[1] for p in part))) + 2)
            if bx1 <= bx0 or by1 <= by0:
                continue
            bw, bh = bx1 - bx0, by1 - by0
            mask_arr = np.zeros((bh, bw), np.uint8)
            mask = Image.frombuffer("L", (bw, bh), mask_arr, "raw", "L", 0, 1)
            mask.readonly = 0
            mask.load()
            ImageDraw.Draw(mask).polygon(
                [(p[0] - bx0, p[1] - by0) for p in part], fill=255)
            _composite_mask_axis(frame, mask_arr, bx0, by0, qx, qy,
                                 rgb_np, alpha_np, sample.state)
            done = True
    return done


def _render_group_sparse(frame: np.ndarray, normals: list[BlockSample],
                         inv_np: np.ndarray, x0: int, y0: int,
                         bw: int, bh: int, width: int, height: int,
                         t: float) -> None:
    """subtract 后可见区域很小时，用 numpy 只写可见像素（避免全屏 paste）。

    仅用于轴对齐的 normal 块（无旋转）；旋转块仍走 PIL affine。
    """
    edge_px = max(1, int(round(EDGE_WIDTH_PX * height / 1080.0)))
    t_bucket = _tile_time(t)
    for sample in normals:
        q = sample.quad
        tw = max(1, int(round(math.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1]))))
        th = max(1, int(round(math.hypot(q[0][0] - q[3][0], q[0][1] - q[3][1]))))
        _rgb, _alpha, rgb_np, alpha_np = _get_tile(sample.state, tw, th, edge_px, t_bucket)
        qx = int(round(q[3][0]))
        qy = int(round(q[3][1]))
        nx0 = max(0, qx)
        ny0 = max(0, qy)
        nx1 = min(width, qx + tw)
        ny1 = min(height, qy + th)
        if nx1 <= nx0 or ny1 <= ny0:
            continue
        sub = frame[ny0:ny1, nx0:nx1]
        m = inv_np[ny0 - y0:ny1 - y0, nx0 - x0:nx1 - x0]
        # 用缓存 index grid 取可见像素（比 np.flatnonzero 快约 2 倍）
        grid = _index_grid(m.shape[0], m.shape[1])
        local = grid.reshape(-1)[m.ravel() != 0]
        if local.size == 0:
            continue
        sub_w = nx1 - nx0
        yy, xx = np.divmod(local, sub_w)
        abs_x = nx0 + xx
        abs_y = ny0 + yy
        tx = np.clip(abs_x - qx, 0, tw - 1)
        ty = np.clip(abs_y - qy, 0, th - 1)
        flat = ty * tw + tx
        src = rgb_np.reshape(-1, 3)[flat]
        a = alpha_np.ravel()[flat].astype(np.uint16)
        # 子块在整帧内连续时用 reshape 视图（扁平 fancy index 比二维 yy,xx 快）
        flat_sub = sub.reshape(-1, 3) if sub.flags.c_contiguous else None
        if flat_sub is not None:
            dst = flat_sub[local].astype(np.uint16)
        else:
            dst = sub[yy, xx].astype(np.uint16)
        # 绝大多数像素是同一个 fill alpha：标量混合（比逐像素 a[:,None] 快 ~2.5 倍），
        # 只有描边像素 alpha 不同，单独补算。
        a0 = int(round(_tile_visual(sample.state, sample.red_layer)[1] * 255.0))
        out = (dst * (255 - a0) + src.astype(np.uint16) * a0 + 127) // 255
        edge = a != a0
        if edge.any():
            ae = a[edge][:, None]
            de = dst[edge]
            se = src[edge].astype(np.uint16)
            out[edge] = (de * (255 - ae) + se * ae + 127) // 255
        out8 = out.astype(np.uint8)
        if flat_sub is not None:
            flat_sub[local] = out8
        else:
            sub[yy, xx] = out8


def _render_group(frame: np.ndarray, normals: list[BlockSample],
                  subtracts: list[BlockSample], x0: int, y0: int,
                  x1: int, y1: int, t: float, height: int,
                  width: int = 0) -> None:
    bw, bh = x1 - x0, y1 - y0
    inv_np = None
    inv_mask = None
    if subtracts:
        axis_all = all(
            abs(s.quad[2][1] - s.quad[3][1]) <= 0.25 and s.quad[2][0] > s.quad[3][0]
            for s in normals)
        if axis_all and len(subtracts) == 1:
            if _render_axis_difference(frame, normals, subtracts[0],
                                       t, height, width or (x0 + bw)):
                return
        inv_mask, inv_np = _build_inv_subtract_mask(subtracts, bw, bh, x0, y0)
        visible = int(np.count_nonzero(inv_np))
        if visible == 0:
            # subtract 完全盖住噪域（f7b00f 类谱面有全屏 subtract），没有可见像素
            del inv_mask
            return
        if axis_all and visible <= 0.22 * bw * bh:
            _render_group_sparse(frame, normals, inv_np, x0, y0, bw, bh,
                                 width or (x0 + bw), height, t)
            del inv_mask
            return
    scratch, im = _get_scratch(bw, bh)
    sub = frame[y0:y1, x0:x1]
    _copy_frame_to_scratch(scratch, sub)
    edge_px = max(1, int(round(EDGE_WIDTH_PX * height / 1080.0)))
    t_bucket = _tile_time(t)
    for sample in normals:
        q = sample.quad
        # quad = [左下, 右下, 右上, 左上]；上边/左边对应纹理的 w/h
        tw = max(1, int(round(math.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1]))))
        th = max(1, int(round(math.hypot(q[0][0] - q[3][0], q[0][1] - q[3][1]))))
        rgb, alpha, _rgb_np, _alpha_np = _get_tile(
            sample.state, tw, th, edge_px, t_bucket, sample.red_layer)
        _paste_sample(im, rgb, alpha, sample, x0, y0, inv_mask)
        if sample.shine > 0.002:
            _paste_shine(im, sample, x0, y0)
    _copy_scratch_to_frame(sub, scratch)
    del inv_np  # 保持 map_buffer 的 numpy buffer 存活到 paste 结束


def _render_blocks_textured(frame: np.ndarray, chart: Any, t: float,
                            width: int, height: int) -> np.ndarray:
    blocks = getattr(chart, "blocks", None) or getattr(chart, "block_areas", None) or []
    if not blocks:
        return frame
    samples: list[BlockSample] = []
    for block in blocks:
        sample = sample_block(block, t, width, height)
        if sample is not None:
            samples.append(sample)
    if not samples:
        return frame
    # 实机参考（audit/_ref/desu_confirm_t0066/86、msg_aligned/full_t0114.60）证明：
    # 红噪域的主体是 **subtract 层**（Desultory 64.16–88.51 有一个全屏 subtract，
    # 正好对应整段红屏；Message 114.6 也是全屏 subtract），普通块在红层上挖出
    # "可见窗口"（Desultory 66 的带状窗口 = 普通块矩形）。没有 subtract 时（Ametrine）
    # 红层就是普通块本身。
    subs_drawable = [s for s in samples if s.is_subtract and s.fill_alpha > 0.004]
    if subs_drawable:
        normals = subs_drawable
        for _s in normals:
            _s.red_layer = True
        # 只有 enable 状态的普通块参与挖窗；appear/disable 阶段的全屏块
        # 不能把红层挖空（Message 114.6 就有一个全屏 appear 块）。
        subtracts = [s for s in samples if not s.is_subtract and s.state == "enable"]
    else:
        normals = [s for s in samples if not s.is_subtract and s.fill_alpha > 0.004]
        subtracts = []
    if not normals:
        return frame
    items: list[tuple[BlockSample, tuple]] = []
    for sample in normals:
        box = sample.bbox_intersect(width, height)
        if box is not None:
            items.append((sample, box))
    if not items:
        return frame
    # 只处理“互相重叠的块组成的连通区域”，互不相交的块不再共用一个全屏 bbox
    n = len(items)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    padded = [(max(0, b[0] - _BBOX_PAD), max(0, b[1] - _BBOX_PAD),
               b[2] + _BBOX_PAD, b[3] + _BBOX_PAD) for _, b in items]
    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_overlap(padded[i], padded[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[tuple[BlockSample, tuple]]] = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item)
    sub_boxes = [(s, s.bbox_intersect(width, height)) for s in subtracts]
    for members in groups.values():
        bx = [b for _, b in members]
        x0 = max(0, min(b[0] for b in bx) - _BBOX_PAD)
        y0 = max(0, min(b[1] for b in bx) - _BBOX_PAD)
        x1 = min(width, max(b[2] for b in bx) + _BBOX_PAD)
        y1 = min(height, max(b[3] for b in bx) + _BBOX_PAD)
        if x1 <= x0 or y1 <= y0:
            continue
        group_box = (x0, y0, x1, y1)
        group_subtracts = [s for s, sb in sub_boxes
                           if sb is not None and _boxes_overlap(sb, group_box)]
        _render_group(frame, [s for s, _ in members], group_subtracts,
                      x0, y0, x1, y1, t, height, width)
    return frame


# ===========================================================================
# 公共入口
# ===========================================================================
def _chart_offset(chart: Any) -> float:
    try:
        return float(getattr(chart, "offset", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def render_blocks(frame: np.ndarray, chart: Any, t: float,
                  width: int, height: int) -> np.ndarray:
    """在 ``frame`` 上原地叠加噪域（``t`` = 歌曲时间，秒；内部加 chart.offset）。

    低层实现（会修改 ``frame``），供 :class:`SceneRenderer` 和 :func:`apply_frame`
    共用。返回同一个 ``frame``。
    """
    if frame is None:
        return frame
    # 以帧本身的尺寸为准（调用方偶尔会传渲染/输出分辨率的组合）
    height, width = int(frame.shape[0]), int(frame.shape[1])
    return _render_blocks_at(frame, chart, float(t) + _chart_offset(chart),
                             width, height)


def apply_frame(frame: np.ndarray, chart: Any, t: float, projector: Any = None,
                *, noise_mode: str = "on") -> np.ndarray:
    """纯函数：返回叠加噪域后的新帧（不修改输入）。

    参数
    ----
    frame       ``(H, W, 3) uint8`` RGB 帧
    chart       :class:`engine.chart.Chart`（读 ``chart.blocks``）
    t           歌曲时间（秒，与 ``render_frame`` 的 ``t`` 同义）
    projector   可选 :class:`layout.Projector`；噪域按**全屏**百分比换算，目前只
                用它校验尺寸（传 None 也可以）
    noise_mode  ``off|auto|on``；``auto`` 遇到无 ``blockAreaList`` 的谱面自动跳过

    结果只依赖 ``(frame, chart, t, width, height)``，同一输入逐字节一致。
    """
    if frame is None:
        return frame
    mode = normalize_mode(noise_mode)
    if mode == "off" or not has_block_areas(chart):
        return frame
    out = np.array(frame, copy=True)
    height, width = out.shape[0], out.shape[1]
    if projector is not None:
        pw, ph = getattr(projector, "width", None), getattr(projector, "height", None)
        # 只在尺寸一致时采用 projector 的尺寸（GUI 可能传渲染分辨率）
        if pw and ph and (int(pw), int(ph)) == (width, height):
            pass
    return _render_blocks_at(out, chart, float(t) + _chart_offset(chart), width, height)


class BlockAreaRenderer:
    """带谱面缓存的噪域渲染器（可选；GUI 预览用 :func:`apply_frame` 即可）。"""

    def __init__(self, chart: Any, *, noise_mode: str = "on"):
        self.chart = chart
        self.noise_mode = normalize_mode(noise_mode)
        self.blocks = list(getattr(chart, "blocks", None)
                           or getattr(chart, "block_areas", None) or [])

    @property
    def active(self) -> bool:
        return self.noise_mode != "off" and bool(self.blocks)

    def draw(self, frame: np.ndarray, tc: float, projector: Any = None,
             *, noise_mode: str = None) -> np.ndarray:
        """``tc`` 是**谱面时间**（已含 chart.offset）；原地绘制并返回 ``frame``。"""
        mode = self.noise_mode if noise_mode is None else normalize_mode(noise_mode)
        if mode == "off" or not self.blocks or frame is None:
            return frame
        height, width = frame.shape[0], frame.shape[1]
        return _render_blocks_at(frame, self.chart, float(tc), width, height)

    def samples(self, tc: float, width: int, height: int) -> list[BlockSample]:
        """该时刻所有活动 block 的几何/视觉采样（供测试/调试）。"""
        out: list[BlockSample] = []
        for block in self.blocks:
            sample = sample_block(block, tc, width, height)
            if sample is not None:
                out.append(sample)
        return out