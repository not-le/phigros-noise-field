"""噪域（``BlockArea``）全屏合成器 —— 按 APK 的 4 路 RT 语义逐 pass 重实现。

本文件是 重写结果：把旧版“画面还没有音符时调出来的近似”换成
``BlockRender`` 真实的 **7 相机 / 12 RT / 6 材质** 链路。每个 pass 对应一个
numpy 函数，公式逐行来自 APK 反汇编 + GLSL 原文（证据表见
``docs/BLOCK_FIELD_REWRITE.md``）。

官方链路（RVA 全部来自 ``audit/_il2cpp/asm/BlockRender_*.txt``）
------------------------------------------------------------------
::

    normalBlockCamera            -> normalBlockRT          (w/8,h/8, fmt16)   [0x1D70A88]
    subtractBlockCamera          -> subtractBlockRT        (w/8,h/8, fmt16)   [0x1D70A98]
    disabledNormalBlockCamera    -> disabledNormalBlockRT  (w/8,h/8, fmt25)   [0x1D70AC0]
    disabledSubtractBlockCamera  -> disabledSubtractBlockRT(w/8,h/8, fmt25)   [0x1D70AD4]
    disabledNormalReadyBlockCamera   -> ...ReadyBlockRT    (w/8,h/8, fmt25)   [0x1D70AE8]
    disabledSubtractReadyBlockCamera -> ...ReadyBlockRT    (w/8,h/8, fmt25)   [0x1D70AFC]

    LateUpdate 0x1D718C4
      Blit(null, composedEnabledBlockRT,  blockComposeMaterial, pass=0)   # 0x1D719C4
      RenderEffects(composedEnabledBlockRT -> effectRT)                   # 0x1D71A00
      Blit(null, composedDisabledBlockRT, blockComposeMaterial, pass=1)   # 0x1D719EC
      RefreshSceneColorCommands:                                          # 0x1D71B9C
          cmd.Blit(CameraTarget, sceneColorRT)          # 整帧 → 1/8 副本
          cmd.Blit(RTI(None), CameraTarget, activeBlockMaterial)

4 路 RT 的语义（材质 ``_ST``/``m_State`` 真值取自
``assets/block/materials.json`` 与 ``audit/_decomp/blockarea.txt`` §2 的属性 ID 表）：

===========  ==================================  ================================  ==========================
RT            尺寸 / 通道                          谁写                              谁读
===========  ==================================  ================================  ==========================
normalBlockRT ``w/8,h/8`` R                       enable 普通块几何                   BlockCompose pass 0
subtractBlockRT ``w/8,h/8`` R                     enable 减法块几何                   BlockCompose pass 0
disabledNormalBlockRT ``w/8,h/8`` XY              disable+appear 普通块               BlockCompose pass 1
disabledSubtractBlockRT ``w/8,h/8`` XY            disable+appear 减法块               BlockCompose pass 1
…ReadyBlockRT ``w/8,h/8`` XY                      **appear** 块（ReadyBlock 材质）    ActiveBlock（disN/disS）
composedEnabledBlockRT ``w/8,h/8`` R              BlockCompose **pass 0**             ActiveBlock ``_ComposeRT``
composedDisabledBlockRT ``w/8,h/8`` XY            BlockCompose **pass 1**             ActiveBlock ``_ReadyComposeRT``
effectRT ``2w,2h`` R                              EdgeMask（膨胀 − compose）           ActiveBlock ``_EffectRT``
sceneColorRT ``w/8,h/8`` RGB                      整帧 1/8 拷贝                        ActiveBlock ``_SceneColor``
touchBlockRT ``w/8,h/8`` R                        touch 相机                          ActiveBlock ``_TouchHoverRT``
===========  ==================================  ================================  ==========================

ActiveBlock 的 uniform→RT 绑定是**确定的**（``audit/_decomp/blockarea.txt:225-232``
的属性 ID 表 + ``BlockRender_Start`` 0x1D70BC0..0x1D70C80 的 7 次 SetTexture）：

=========================================  ======  ==============================
ActiveBlock uniform                        属性ID   绑定的 RT（Start 0x1D70Bxx）
=========================================  ======  ==============================
``_EffectRT``                              0x18    effectRT             [0x1D70BC0]
``_ComposeRT``                             0x14    composedEnabledBlockRT[0x1D70BE0]
``_SceneColor``                            0x10    sceneColorRT         [0x1D70C00]
``_ReadyComposeRT``                        0x3C    composedDisabledBlockRT[0x1D70C20]
``_DisabledNormalBlockRT``                 0x08    …NormalReadyBlockRT  [0x1D70C40]
``_DisabledSubtractBlockRT``               0x0C    …SubtractReadyBlockRT[0x1D70C60]
``_TouchHoverRT``                          0x20    touchBlockRT         [0x1D70C80]
=========================================  ======  ==============================

> ⚠ 旧实现（``apply_block_field_legacy``）把 ``_SceneColor`` 当成“被流场位移的
> 背景”整帧贴回去 —— **GLSL 里不是这样**：``_SceneColor`` 只喂给 spark 层的
> HSV 色相/饱和（[F:194] → [F:236-283]），既不改变可见背景也不擦除音符。
> 真正决定可见结果的是末尾的 ``Blend SrcAlpha OneMinusSrcAlpha``：
> ``out = dst*(1-alpha) + rgb*alpha``（像素证据见 docs 对照图）。

坐标约定
--------
内部一律用 **GLSL uv**：``u = (x+0.5)/W``、``v = 1-(y+0.5)/H``（v 向上），
取样时才换算成 numpy 的 row = ``(1-v)*H``。这样每条公式都能和 GLSL 行号一一对应。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

try:                                        # OpenCV makes remap/upscale ~10x faster
    import cv2 as _CV2
except Exception:                           # pragma: no cover
    _CV2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
#: 贴图/材质目录：默认仓库内 ``assets/block``，可用 ``NOISEFIELD_ASSETS`` 覆盖。
ASSET_DIR = os.path.abspath(os.environ.get(
    "NOISEFIELD_ASSETS",
    os.path.join(os.path.dirname(HERE), "assets", "block")))

#: 块 RT 相对屏幕的分辨率除数。``BlockRender.Start`` 里 ``CreateRenderTexture``
#: 的宽高是 ``asr #3``（右移 3 位 = /8，0x1D7091C 附近）；SPEC_ActiveBlock §1.1
#: 给的是 ``w/8, h/8``，这里一致。
LOW_SCALE = 8

#: ``sceneColorRT``（``_SceneColor``，噪域里"颗粒"的来源）的降采样倍数。
#:
#: ★ 2026-12-07 取证（`BlockRender.Start` 0x1D70850-0x1D708C4）：
#:   第一条 `CreateRenderTexture`（→ `[x19,#0xa8]` = `sceneColorRT`）的宽高 =
#:   **`(Screen.width, Screen.height) × 魔数 0x2AAAAAAB / 2³²`**，而
#:   0x2AAAAAAB / 2³² = **1/6**；两个调用点经 thunk 解析到
#:   ``UnityEngine.Screen::get_width()`` / ``get_height()``（libil2cpp 字符串表实测）。
#:   与 ActiveBlock 的 ``_BackgroundPixelScale = 6.0``（6 px 马赛克 uv）自洽：
#:   6 px 格正好等于 1/6 RT 的纹素格。
#:   旧实现是 **/3**（注释「屏幕 1/3」），即 RT 比实机细一倍 —— 每次 6 px 格取到的是
#:   2×2 纹素里的 1 个而不是 1 个纹素本身，颗粒纹理不同。
#:   **2026-12-07 定案：默认 /6（实机约定）**；`PHI_SCENE_SCALE=3` 回到旧输出行为。
SCENE_SCALE = 6
try:                                                  # pragma: no cover - 环境钩子
    _ss = int(os.environ.get("PHI_SCENE_SCALE") or 6)
    SCENE_SCALE = _ss if _ss in (3, 6) else 6
except Exception:
    SCENE_SCALE = 6

#: Unity 内置 ``_Time = (t/20, t, 2t, 3t)``。块的两处位移场用的是 ``_Time.x``
#: （``Unlit/BlockCompose`` pass 0 的 ``A = _Time.x * _DisplaceSpeed``、
#: ``Unlit/ActiveBlock`` [F:161] 同式），即 **t/20**；白扫光/噪声/SDF 用的是
#: ``_Time.y = t``。旧实现两处都拿谱面 t 直接乘 → 位移场快 20 倍。
TIME_X_SCALE = 1.0 / 20.0

#: 预告窗口长度（秒）。`PreviewBlockControl.UpdateBlockActivation`（0x1CDE038）在
#: ``enableTime - disabledBlockReadyDuration <= t < enableTime`` 时把块切到
#: **readyLayer**（ReadyBlock 材质 = add 白扫光，sprite alpha 同时由 0 变 1）；
#: ``t < enableTime - dur`` 时是 disabledLayer（DisabledBlock 材质，不产生屏幕可见色）。
#: ``disabledBlockReadyDuration`` 是块 prefab 上的序列化值（base.apk 里没有），
#: 用 desu_confirm 实测：左侧区域亮度在 26.25→26.30 阶跃（+11），该块 enable=26.8
#: → **≈0.5 s**。可用 ``PHI_BLOCK_READY_DUR`` 覆盖。
READY_SECONDS = 0.5
try:                                                  # pragma: no cover - 环境钩子
    READY_SECONDS = float(os.environ.get("PHI_BLOCK_READY_DUR") or READY_SECONDS)
except Exception:
    pass

#: ``_DisplaceMap_ST`` / ``_NoiseMap_ST`` / ``_SparkMap_ST`` 的 Tiling（Offset 未导出，
#: 按 0 处理；来源 ``audit/_decomp/block_assets_report.md:76``）。
DISPLACE_ST = (0.80, 0.30)
NOISE_ST = (1.5, 1.46)
SPARK_ST = (3.0, 1.2)

#: ★ 2026-12-05 `Unlit/DisabledBlock`（预告层）**自己**的纹理尺度与位移强度，
#: 取自 ``assets/block/materials.json`` → ``materials.DisabledBlock.textures``：
#:   ``_DisplaceMap``(BlockNoise1) scale = (0.5, 0.2)
#:   ``_SparkMap``(PointNoise)    scale = (3.0, 1.2)
#:   ``_SparkDisplaceIntensity``  = 2.29
#: 以前预告层误用了 ActiveBlock 的 ``DISPLACE_ST=(0.8,0.3)``，位移场采样尺度不对。
DISABLED_DISPLACE_ST = (0.50, 0.20)
DISABLED_SPARK_ST = (3.0, 1.2)
DISABLED_SPARK_DISPLACE = 2.29


# ---------------------------------------------------------------------------
# 材质参数（全部有 APK 出处；来源 = assets/block/materials.json::ActiveBlock）
# ---------------------------------------------------------------------------
#: ``Unlit/ActiveBlock`` 材质保存值。键名去掉前导下划线。
DEFAULT_PARAMS = {
    # -- 填充 / 描边（material.colors）--------------------------------------
    "EdgeColor": (1.0, 0.3301885724, 0.3301885724),      # _EdgeColor
    "EdgeOpacity": 0.800000011920929,                     # _EdgeOpacity
    "FillColor": (0.7132074833, 0.2354929596, 0.2354929596),   # _FillColor
    "FillStrength": 0.6669999957084656,                   # _FillStrength
    "FillOpacity": 0.6669999957084656,                    # _FillOpacity
    # -- spark（material.colors / floats）-----------------------------------
    "SparkTint": (1.0, 0.2849056721, 0.2849056721),       # _SparkTint
    "SparkMapOpacity": 5.690000057220459,                 # _SparkMapOpacity
    "SparkHueShiftAmount": 0.20000000298023224,           # _SparkHueShiftAmount
    "SparkDisplaceIntensity": 2.390000104904175,          # _SparkDisplaceIntensity
    # -- 背景位移场（ActiveBlock 自己的那份）---------------------------------
    "DisplaceBlendIntensity": 0.41100001335144043,        # _DisplaceBlendIntensity
    "DisplaceSpeed": 1.5,                                 # _DisplaceSpeed
    "DisplaceStrength": 0.15000000596046448,              # _DisplaceStrength
    "DisplaceDirection": (1.0, 1.0),                      # _DisplaceDirection.xy
    "BackgroundPixelScale": 6.0,                          # _BackgroundPixelScale
    # -- 白扫光（ReadyBlock / ActiveBlock 共用）-----------------------------
    "ShineSpeed": 37.900001525878906,                     # _ShineSpeed
    "ShineBrightness": 0.11999999731779099,               # _ShineBrightness
    "ShineColor": (1.0, 1.0, 1.0),                        # _ShineColor
    # -- 红噪域（只有 touch hover>0 才走，本项目无触摸 → 恒为 0）-------------
    "NoiseTint": (1.0, 0.0, 0.0),                         # _NoiseTint
    "NoiseEvoSpeed": 0.029999999329447746,                # _NoiseEvoSpeed
    "NoiseDirChangeSpeed": 60.0,                          # _NoiseDirChangeSpeed
    "NoiseDisplaceStrength": 1.0,                         # _NoiseDisplaceStrength
    "NoiseRadius": 0.47999998927116394,                   # _NoiseRadius
    "NoiseSmoothness": 1.0,                               # _NoiseSmoothness
    "SDFCellSize": 0.10999999940395355,                   # _SDFCellSize
    "SDFSmoothness": 0.6299999952316284,                  # _SDFSmoothness
    "SDFFalloff": 0.3400000035762787,                     # _SDFFalloff
    "SDFMoveSpeed": 9.300000190734863,                    # _SDFMoveSpeed
    # -- BlockCompose 材质（BlockCompose 自己的 _Displace*）-----------------
    "ComposeDisplaceSpeed": 2.5899999141693115,           # materials.BlockCompose._DisplaceSpeed
    "ComposeDisplaceStrength": 0.10000000149011612,       # materials.BlockCompose._DisplaceStrength
    "ComposeDisplaceDirection": (0.5, 0.5),               # materials.BlockCompose._DisplaceDirection
    #: ``_DisplaceMap_ST``（BlockCompose 侧）= BlockNoise1 scale **(2.13, 1.02)**
    #: （``audit/_decomp/block_assets_report.md:77``；pass 0 的 vertex 里
    #: ``vs_TEXCOORD1 = TEXCOORD0 * _DisplaceMap_ST``，见
    #: ``audit/_decomp/_t348_blockcompose_full.txt:20``）。
    "ComposeDisplaceMapScale": (2.13, 1.02),
    # -- 预告 / 失效（DisabledBlock 材质，见 materials.DisabledBlock）----------
    #: ``DisabledBlock`` 的填充是**半透明暗红**：`_FillColor * _FillOpacity = 0.4`，
    #: 叠在亮背景上就是画面上「淡红」；`_EdgeColor` 纯白、`_EdgeOpacity = 1.0`。
    "DisabledFillColor": (0.49699997901916504, 0.13769999146461487, 0.13769999146461487),
    "DisabledFillOpacity": 0.4000000059604645,
    "DisabledEdgeColor": (1.0, 1.0, 1.0),
    "DisabledEdgeOpacity": 1.0,
    "DisabledSparkTint": (0.31130000948905945, 0.07780000567436218, 0.07780000567436218),
    "DisabledSparkMapOpacity": 3.5,
    "DisabledSparkDisplaceIntensity": 2.2899999618530273,
    "DisabledDisplaceSpeed": 0.30000001192092896,
    "DisabledDisplaceBlendIntensity": 0.33399999141693115,
    # -- EdgeMask（膨胀核）-------------------------------------------------
    #: ``edgeSize`` (@0x120, ``BlockRender_Start`` 0x1D725CC 写入) 决定
    #: RenderEffects 里 EdgeMask 的膨胀次数；序列化值不在已导出的转储里。
    #: 取 1 = 只走 RenderEffects 的最后一次 pass(=1)，即 GLSL 的 ``dilate - compose``。
    "EdgeSize": 1,
}


@dataclass
class BlockFieldMaterials:
    params: dict
    noise: np.ndarray | None
    spark: np.ndarray | None
    displace: np.ndarray | None

    def p(self, key: str):
        return self.params.get(key, DEFAULT_PARAMS.get(key))


_CACHE: dict[str, BlockFieldMaterials] = {}


def _load_npy(name: str) -> np.ndarray | None:
    """按 ``<name>.npy`` / ``<name>_raw.npy`` / ``<name>.png`` 找贴图。

    ``.npy`` 是逐位精确的 0..1 浮点缓存（仓库自带）；``.png`` 是给
    "自己从 APK 导出贴图" 的用法留的退路（8 bit 量化，与官方浮点值差 ≤1/255）。
    """
    for cand in (name + ".npy", name + "_raw.npy"):
        path = os.path.join(ASSET_DIR, cand)
        if os.path.isfile(path):
            arr = np.load(path).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            return arr
    png = os.path.join(ASSET_DIR, name + ".png")
    if os.path.isfile(png):
        from PIL import Image
        return np.asarray(Image.open(png).convert("L"),
                          dtype=np.float32) / np.float32(255.0)
    return None


def load_materials() -> BlockFieldMaterials:
    key = os.path.abspath(ASSET_DIR)
    if key in _CACHE:
        return _CACHE[key]
    params = dict(DEFAULT_PARAMS)
    mats_path = os.path.join(ASSET_DIR, "materials.json")
    if os.path.isfile(mats_path):
        try:
            data = json.load(open(mats_path, encoding="utf-8"))
            active = (data.get("materials") or {}).get("ActiveBlock") or {}
            for name in ("floats", "colors"):
                for k, v in (active.get(name) or {}).items():
                    kk = k.lstrip("_")
                    if isinstance(v, dict):
                        v = (v.get("r", 0.0), v.get("g", 0.0), v.get("b", 0.0))
                    if kk in params:
                        params[kk] = v
            compose = (data.get("materials") or {}).get("BlockCompose") or {}
            for name in ("floats", "colors"):
                for k, v in (compose.get(name) or {}).items():
                    kk = k.lstrip("_")
                    if kk == "DisplaceSpeed":
                        params["ComposeDisplaceSpeed"] = float(v)
                    elif kk == "DisplaceStrength":
                        params["ComposeDisplaceStrength"] = float(v)
                    elif kk == "DisplaceDirection" and isinstance(v, dict):
                        params["ComposeDisplaceDirection"] = (v.get("r", 0.5), v.get("g", 0.5))
            tex = (compose.get("textures") or {}).get("_DisplaceMap") or {}
            if tex.get("scale"):
                params["ComposeDisplaceMapScale"] = tuple(tex["scale"])
        except Exception:                              # noqa: BLE001 - 材质缺字段时用缺省
            pass
    mats = BlockFieldMaterials(
        params=params,
        noise=_load_npy("FD_Noise_00000"),
        spark=_load_npy("PointNoise"),
        displace=_load_npy("BlockNoise1"),
    )
    _CACHE[key] = mats
    return mats


# ---------------------------------------------------------------------------
# 采样器（GLSL 语义：uv 中心对齐；wrap 与 filter 均按 APK 的 TextureSettings）
# ---------------------------------------------------------------------------
#: 官方 TextureSettings（`audit/_decomp/_t340_tex_filter.py` 读出）：
#:   BlockNoise1(256², R8)  FilterMode=Point  Wrap=Mirror
#:   PointNoise (128², R8)  FilterMode=Point  Wrap=Repeat
#:   FD_Noise_00000(256²)   FilterMode=Point  Wrap=Mirror   （只在触摸分支用）
#:   Block(32², R8)         FilterMode=Point  Wrap=Clamp
#: 13 张块 RT 里只有 effectRT 是 Bilinear，其余全是 Point（`CreateRenderTexture`
#: 第 5 参 = FilterMode，默认 0）。
def _mirror_uv(x: np.ndarray) -> np.ndarray:
    """Unity ``TextureWrapMode.Mirror``：以 1 为周期镜像（周期 2）。"""
    p = np.mod(x, 2.0)
    return np.where(p > 1.0, 2.0 - p, p)


def _nearest_index(u: np.ndarray, v: np.ndarray, wrap: str, w: int, h: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Point 过滤的纹素索引（与 ``_sample(nearest=True)`` 逐位一致）。

    返回 ``(xi, yi)``，已夹到 ``[0,w-1]/[0,h-1]``；调用方可以一次算索引、
    再对多张同尺寸 RT 取值（compose 的 normal/subtract 就是同一组索引）。
    """
    f32 = np.float32
    u = np.asarray(u, dtype=f32)
    v = np.asarray(v, dtype=f32)
    if wrap == "mirror":
        mu = u - f32(2.0) * np.floor(u * f32(0.5))
        mv = v - f32(2.0) * np.floor(v * f32(0.5))
        mu = np.where(mu > f32(1.0), f32(2.0) - mu, mu)
        mv = np.where(mv > f32(1.0), f32(2.0) - mv, mv)
        xi = np.floor(mu * f32(w))
        yi = np.floor((f32(1.0) - mv) * f32(h))
    elif wrap == "clamp":
        xi = np.floor(u * f32(w))
        yi = np.floor((f32(1.0) - v) * f32(h))
    else:
        xi = np.floor(np.mod(u, f32(1.0)) * f32(w))
        yi = np.floor(np.mod(f32(1.0) - v, f32(1.0)) * f32(h))
    np.clip(xi, 0.0, f32(w - 1), out=xi)
    np.clip(yi, 0.0, f32(h - 1), out=yi)
    return xi.astype(np.int32), yi.astype(np.int32)


def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray,
            *, nearest: bool = False, wrap: str = "repeat") -> np.ndarray:
    """双线性/最近邻取样。``u,v`` 是 GLSL uv（v 向上）；``wrap`` = repeat|mirror|clamp。"""
    h, w = tex.shape[:2]
    wrap = (wrap or "repeat").lower()
    if (nearest and getattr(u, "ndim", 1) == 2 and tex.ndim == 2
            and wrap in ("mirror", "clamp")):
        # 最近邻不用 cv2.remap：RT 全是 Point 过滤，索引就是
        # floor(mirror/clamp(u)*size)；直接整数索引比 remap 少一层
        # map 分配/边界模式解释，输出数组逐位一致（见 audit/_blocks_opt/verify.py）。
        xi, yi = _nearest_index(u, v, wrap, w, h)
        return tex[yi, xi]
    if wrap == "mirror":
        u = _mirror_uv(np.asarray(u, dtype=np.float32))
        v = _mirror_uv(np.asarray(v, dtype=np.float32))
        border = "clamp"
    elif wrap == "clamp":
        border = "clamp"
    else:
        border = "repeat"
    if _CV2 is not None and getattr(u, "ndim", 1) == 2:
        # GL 的 texel 中心在 (i+0.5)/size → cv2 的像素中心在整数坐标。
        mapx = (u * w - 0.5).astype(np.float32, copy=False)
        mapy = ((1.0 - v) * h - 0.5).astype(np.float32, copy=False)
        border_mode = (_CV2.BORDER_WRAP if border == "repeat"
                       else _CV2.BORDER_REPLICATE)
        return _CV2.remap(tex, mapx, mapy,
                          interpolation=_CV2.INTER_NEAREST if nearest else _CV2.INTER_LINEAR,
                          borderMode=border_mode)
    uu = u % 1.0 if border == "repeat" else np.clip(u, 0.0, 1.0 - 1e-6)
    vv = (1.0 - v) % 1.0 if border == "repeat" else np.clip(1.0 - v, 0.0, 1.0 - 1e-6)
    if nearest:
        x = np.floor(uu * w).astype(np.int32) % w
        y = np.floor(vv * h).astype(np.int32) % h
        return tex[y, x]
    xf = uu * w - 0.5
    yf = vv * h - 0.5
    x0 = np.floor(xf)
    y0 = np.floor(yf)
    fx = (xf - x0).astype(np.float32)
    fy = (yf - y0).astype(np.float32)
    x0 = x0.astype(np.int32)
    y0 = y0.astype(np.int32)
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    x0 = x0 % w
    y0 = y0 % h
    a = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    b = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return a * (1 - fy) + b * fy


def _snap(u: np.ndarray, v: np.ndarray, w: int, h: int,
          block: float) -> tuple[np.ndarray, np.ndarray]:
    """GLSL ``floor(uv*S/B)*B + B*0.5`` 再除回 uv（`_BackgroundPixelScale` 马赛克）。"""
    block = max(float(block), 1.0)
    px = np.floor(u * w / block) * block + block * 0.5
    py = np.floor(v * h / block) * block + block * 0.5
    return px / float(w), py / float(h)


_UV_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


_SCALED_UV_CACHE: dict[tuple[int, int, float, float],
                       tuple[np.ndarray, np.ndarray]] = {}


def _scaled_uv_grid(w: int, h: int, stx: float, sty: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """``uv_grid * _DisplaceMap_ST`` 的静态缓存（每帧省两次 240×135 乘法）。"""
    key = (w, h, float(stx), float(sty))
    hit = _SCALED_UV_CACHE.get(key)
    if hit is None:
        uvx, uvy = _uv_grid(w, h)
        hit = (uvx * float(stx), uvy * float(sty))
        _SCALED_UV_CACHE[key] = hit
    return hit


def _uv_grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """全屏 GLSL uv 网格（v 向上）。按分辨率缓存（视频渲染逐帧复用）。"""
    key = (w, h)
    grid = _UV_CACHE.get(key)
    if grid is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grid = ((xx + 0.5) / float(w), 1.0 - (yy + 0.5) / float(h))
        _UV_CACHE[key] = grid
    return grid


def _uv_grid_img(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """旧实现的图像空间 uv 网格（v 向下；仅为 A/B 保留）。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xx + 0.5) / float(w), (yy + 0.5) / float(h)


def _upscale(arr: np.ndarray, width: int, height: int, *,
             nearest: bool = True) -> np.ndarray:
    """放大到全屏。缺省 **nearest**：块 RT 是 ``FilterMode.Point``（APK 13 张里 12 张）。

    ``effectRT`` 虽然创建时是**唯一 Bilinear** 的那张（`Start` 0x1D70A2C-0x1D70A44：
    ``lsl w20,w20,#1`` + ``mov w4,#1``），但 `ActiveBlock.fragment` 取样前把 uv
    ``floor`` 到 effectRT 纹素中心（GLES3 反编译 209-213 行），双线性在中心点上等于
    Point ⇒ 描边仍然按 4 px 网格量化。``PHI_EFFECT_LINEAR=1`` 可回到"真插值"做 A/B。
    """
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    interp = _CV2.INTER_NEAREST if nearest else _CV2.INTER_LINEAR
    if _CV2 is not None:
        if arr.ndim == 2 and arr.dtype == np.float32 and arr.flags.c_contiguous:
            # 预分配 dst：cv2.resize 的 dsize 路径不分配临时缓冲，1/4→全屏
            # 双线性 1080p 从 ~1.8 ms 降到 ~0.2 ms（每帧都跑，值得）。
            dst = np.empty((height, width), np.float32)
            return _CV2.resize(arr, (width, height), dst=dst, interpolation=interp)
        return _CV2.resize(arr, (width, height), interpolation=interp)
    im = Image.fromarray(arr.astype(np.float32), mode="F")
    pil = Image.NEAREST if nearest else Image.BILINEAR
    return np.asarray(im.resize((width, height), pil), dtype=np.float32)


def _downscale_area(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    if _CV2 is not None:
        return _CV2.resize(arr, (width, height), interpolation=_CV2.INTER_AREA)
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.asarray(im.resize((width, height), Image.BOX), dtype=np.float32)
    chans = [_downscale_area(arr[..., c], width, height) for c in range(arr.shape[2])]
    return np.stack(chans, axis=-1)


def _downscale_linear(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """``cmd.Blit(CameraTarget → sceneColorRT)`` 的等价下采样：**单次双线性**。

    APK 的 ``RefreshSceneColorCommands`` 0x1D71B9C 只调 ``cmd.Blit(src, dst)``（无材质），
    走 Unity 默认全屏 blit：每个 dst 像素在映射位置取一次源采样，源相机 RT 的
    filterMode 是 Bilinear ⇒ 效果 = 4 tap 双线性（不是 box average）。
    ``PHI_SCENE_FILTER=linear`` 时用于 ``_SceneColor``（默认 point = 现有输出行为）。
    """
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    if _CV2 is not None:
        return _CV2.resize(arr, (width, height), interpolation=_CV2.INTER_LINEAR)
    chans = []
    for c in range(arr.shape[2] if arr.ndim == 3 else 1):
        plane = arr[..., c] if arr.ndim == 3 else arr
        im = Image.fromarray(plane.astype(np.float32), mode="F")
        chans.append(np.asarray(im.resize((width, height), Image.BILINEAR), dtype=np.float32))
    return np.stack(chans, axis=-1) if arr.ndim == 3 else chans[0]


def _downscale_point(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Point 下采样：每个目标纹素取**它自己的中心**落在的那个源像素。

    ★ 2026-12-07：之前用 ``cv2.resize(INTER_NEAREST)``，它的映射是 ``src = i*scale``
    （取格**左上角**），与 APK 的 ``cmd.Blit`` 不一致：blit 时 dst 像素 i 的采样位置是
    ``(i+0.5)*scale``（纹素中心）⇒ 存的是格**心**像素。改成手写 gather 后与
    ``block_field_gl.scene_pt()``（同样用 ``floor((c+0.5)*ratio)``）逐位同约定。

    ``sceneColorRT`` = Screen/6（见 :data:`SCENE_SCALE`），只用于 ``_SceneColor``。
    """
    if arr.shape[0] == height and arr.shape[1] == width:
        return arr
    h, w = arr.shape[:2]
    ys = np.minimum(((np.arange(height, dtype=np.float64) + 0.5) * (h / float(height)))
                    .astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(width, dtype=np.float64) + 0.5) * (w / float(width)))
                    .astype(np.int64), w - 1)
    return np.take(np.take(arr, ys, axis=0), xs, axis=1)


def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _normalize2(vec) -> tuple[float, float]:
    vx, vy = float(vec[0]), float(vec[1])
    n = math.hypot(vx, vy)
    if n <= 1e-12:                       # GLSL inversesqrt(0) = inf；退回 (1,0)
        return 1.0, 0.0
    return vx / n, vy / n


# ---------------------------------------------------------------------------
# 光栅化：4 组块几何 → 1/8 屏 RT
# ---------------------------------------------------------------------------
def _degenerate_quad(quad: list) -> bool:
    """四边形面积是否 ~0（四个点共线/重合）。

    ★ 2026-12-06：谱面里会出现 ``scale=0`` 的退化块（例如 ハテ IN #286
    t≈70.05，`rect=(389,540)-(1531,540)`）。**GPU 光栅化零面积三角形不产生任何片元**，
    所以实机什么都不画；PIL ``draw.polygon`` 却会把这条线当 1 px 细线填出来。
    两条光栅化路径都要先排除这种退化 quad。
    """
    if not quad or len(quad) < 3:
        return True
    area = 0.0
    for i in range(len(quad)):
        ax, ay = float(quad[i][0]), float(quad[i][1])
        bx, by = float(quad[(i + 1) % len(quad)][0]), float(quad[(i + 1) % len(quad)][1])
        area += ax * by - bx * ay
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    bb = (max(xs) - min(xs)) * (max(ys) - min(ys))
    return abs(area) <= 1e-7 * max(1.0, bb)


def _poly_exclusive_mask(size: tuple[int, int], quads: list,
                         sx: float, sy: float) -> np.ndarray:
    """subtract（减）方块专用遮罩：**只保留"恰好被 1 个块覆盖"的像素**。

    ★ 2026-12-05 实机取证（Ametrine AT t=76.0–80.4，combo 290 那段）：

    屏上只有 4 条 blockArea（#1/#8 正常 + #9normal + #10subtract，#8 也是 subtract），
    #8 = x .33–.67 全高竖条、#10 = 全宽顶带（y .833–1.167）。两者在
    "x .33–.67 ∩ 顶带" 处**重叠**。实机这一块**有**噪域，而"并集"模型算出来是
    `N=1, S=1 → |S-N| = 0`（无噪域）。逐帧对时间线：实机顶带正中的 R−B 在
    77.38–78.00 与 79.00–79.12 是 +46~+47（有噪域），79.50/79.62 是 +21/+14
    （#10 正在滑出、只有一部分重叠 → 部分有），80.0 以后归零；而**"恰好 1 个块"
    遮罩的时间线（0→0.09→0.18→0.27→0.45→0.64→0.91→1.00 再回落）与实机逐帧吻合**，
    并集遮挡罩在这段恒为 0。

    APK 侧的成因：`SubtractBlockBlender` 材质 `_ClampThresholdLow=0.09`、
    `_ClampThresholdHigh=0.12`（materials.json），fragment 把 `_MainTex` 采样值
    夹在 `[0.09,0.12)` 内输出 1、否则 0（`_t349_Unlit__SubtractBlockBlender.txt`）：
    每个 subtract 块只写 ~0.1，两块叠加 = 0.2 → 出带 → 0。即**重叠的减方块互相抵消**，
    等价于"恰好被一个减块覆盖"才记 1（不是异或：3 块重叠时 0.3 也出带 → 0）。
    """
    w, h = size
    if not quads:
        return _zero_mask(w, h)
    if len(quads) == 1:
        return _poly_mask(size, quads, sx, sy)
    if MASK_BIN:
        #: APK 的 subtract 块也是画进 W/8·H/8 的 R8 Point RT（纹素中心 0/1），
        #: 所以按同一套硬边判定累计"被几个减块覆盖"。
        count = np.zeros((h, w), np.int16)
        for quad in quads:
            count += (_raster_texel_centers(size, [quad], sx, sy) > 0.5).astype(np.int16)
    else:
        #: subtract 掩码单独的超采样开关（1 = 硬边）。相切的两块在 AA 下会烘出
        #: 半强度细缝（"淡红线"）；硬边则把缝还原成 1 texel 硬边。
        ss = EXCL_SS
        count = np.zeros((h * ss, w * ss), np.int16)
        for quad in quads:
            if _degenerate_quad(quad):
                continue
            im = Image.new("L", (w * ss, h * ss), 0)
            draw = ImageDraw.Draw(im)
            pts = [(p[0] * sx * ss, p[1] * sy * ss) for p in quad]
            if len(pts) >= 3:
                draw.polygon(pts, fill=1)
            count += np.asarray(im, dtype=np.int16)
    # ★ 2026-12-05 修「相切的两个 subtract 块之间出现一条红线」：
    #   谱面里存在**边贴边相切**的减方块（Leave All Behind AT t=64.5：两块中心相距
    #   正好一个块宽，屏幕 x 上 960 处共边）。PIL 的 polygon 填充会**两侧都把边界
    #   像素算进去** → 共边那一列 count=2 → 旧规则 `count==1` 判 0 → 缝上冒出 1 texel
    #   噪域；实机里硬件光栅化不会把一个像素同时算进两块，那里应当是完整空洞
    #   （实机报"这里应该什么都没有"）。
    #   而实机又有另一条证据（Ametrine AT t=76–80，combo 290）：**真正输出重叠**的
    #   两个减方块要还原成噪域（`_ClampThreshold` 叠加出带）。
    #   两者兼顾：`count>=2` 的区域先做 1 texel 的形态学开运算——细缝（1 texel 宽）
    #   被去掉（当作单块覆盖→空洞），**输出重叠区保留**（仍按实机还原噪域）。
    thin_two = count >= 2
    if thin_two.any():
        from scipy import ndimage as _ndi          # 本机自带，非热路径
        thin_two = _ndi.binary_opening(
            thin_two, structure=np.ones((3, 3), bool))
    cover = ((count >= 1) & ~thin_two).astype(np.uint8) * 255
    if MASK_BIN:
        return cover.astype(np.float32) / 255.0
    im = Image.fromarray(cover)
    if ss != 1:
        im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


#: 掩码光栅化超采样倍数。2 = 现有实现（2× 超采样 + PIL BILINEAR 降到 1×）；
#: 1 = **硬边**（按 1× 像素中心直接填充，无抗锯齿）。APK 里块是 SpriteRenderer +
#: Point 采样，**本身就是硬边**；2 会在掩码边缘产生 0<v<1 的半覆盖像素，在
#: "两个 subtract 块相切的细缝"上会显成一条**淡淡的红线**（实机报的
#: Leave All Behind AT combo 315 那条）。`PHI_BLOCK_MASK_SS=1|2` 切换，默认 2。
MASK_SS = 2
try:                                                  # pragma: no cover - 环境钩子
    MASK_SS = max(1, int(os.environ.get("PHI_BLOCK_MASK_SS") or 2))
except Exception:
    MASK_SS = 2


#: subtract（互斥）掩码单独的超采样倍数。★ 默认 **1（硬边）**：AA 会在相切的
#: 两个 subtract 块之间烘出半强度细缝 → 屏幕上一条"淡淡的红色噪域线"
#: （Leave All Behind AT t=64.5 实测：淡红像素 19428 → 7410；与实机 mean|Δ|
#:  14.46 → 14.63，代价可忽略）。普通 normal 掩码仍保留 MASK_SS=2 的抗锯齿。
EXCL_SS = 1
try:                                                  # pragma: no cover - 环境钩子
    EXCL_SS = max(1, int(os.environ.get("PHI_BLOCK_EXCL_SS") or 1))
except Exception:
    EXCL_SS = 1

#: ★ 2026-12-06：**默认按 RT 纹素中心 0/1 光栅化**（APK 的块 RT 是 W/8·H/8、Point、
#: 无 MSAA ⇒ 覆盖率只有 0/1）。旧的 2× 超采样会给"比一个纹素还细的块"烘出 0.427
#: 半覆盖，被 compose 的流场位移抹成屏幕上/下边缘的"鬼影噪域边缘"。
#: `PHI_BLOCK_MASK_BIN=0` 回到旧路径。
MASK_BIN = os.environ.get("PHI_BLOCK_MASK_BIN", "1") != "0"


_TEXEL_COORD_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


_ZERO_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _zero_mask(w: int, h: int) -> np.ndarray:
    """共享的只读全 0 掩码（空分组不分配/清零；调用方只读或另建新数组）。"""
    key = (w, h)
    hit = _ZERO_CACHE.get(key)
    if hit is None:
        hit = np.zeros((h, w), np.float32)
        hit.flags.writeable = False
        _ZERO_CACHE[key] = hit
    return hit


def _texel_coords(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """RT 纹素中心的 1D 坐标（x, y），按 (w,h) 缓存；光栅化热路径每帧复用。"""
    key = (w, h)
    hit = _TEXEL_COORD_CACHE.get(key)
    if hit is None:
        hit = (np.arange(w, dtype=np.float64) + 0.5,
               np.arange(h, dtype=np.float64) + 0.5)
        _TEXEL_COORD_CACHE[key] = hit
    return hit


def _raster_texel_centers(size: tuple[int, int], quads: list,
                          sx: float, sy: float) -> np.ndarray:
    """按 **RT 纹素中心是否落在四边形内** 光栅化（0/1 硬边，无抗锯齿）。

    ★ 2026-12-06 实测「上下屏幕边缘有很浅的噪域边缘…这里应该什么都没有」
    的根因：APK 的块 RT 是 **W/8·H/8 的 R8 + Point 采样、没有 MSAA**
    （`NOISE_COLOR_APK_AUDIT.md` §6 表格：normalBlockRT/subtractBlockRT 全是 W/8·H/8、
    Point），Unity 往这种 RT 里光栅化一个网格时**每个纹素只有一个采样点（纹素中心）**，
    覆盖率只有 0/1：**比一个纹素还细的块（例如刚出现、scaleY≈0 的 1~3 px 细条）
    一个纹素都打不中，RT 里是全 0 —— 屏幕上什么都没有**。

    旧实现用 2× 超采样 + BILINEAR 降到 1×（`MASK_SS=2`），细条会得到 0.427 的
    **半覆盖**：compose 变成 0.427，再被 `Unlit/BlockCompose` 的 0.1 流场位移
    抹开到 ±100 px，于是屏幕上下边缘出现一条「很浅、颜色像非活跃噪域、
    但边缘是生效噪域锯齿」的鬼影横带。改成纹素中心判定后细条直接不进掩码，
    鬼影消失；覆盖整个纹素时按 1.0 进掩码（与实机一致）。

    ``PHI_BLOCK_MASK_BIN=0`` 可回到旧的超采样路径做 A/B。
    """
    w, h = size
    if not quads:
        return _zero_mask(w, h)
    out = np.zeros((h, w), np.float32)
    px_all, py_all = _texel_coords(w, h)
    for quad in quads:
        n = len(quad)
        if n < 3:
            continue
        pts = [(float(p[0]) * sx, float(p[1]) * sy) for p in quad]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs))))
        x1 = min(w, int(math.ceil(max(xs))))
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(h, int(math.ceil(max(ys))))
        if x1 <= x0 or y1 <= y0:
            continue
        area = 0.0
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            area += ax * by - bx * ay
        bb = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if abs(area) <= 1e-7 * max(1.0, bb):
            continue
        sign = 1.0 if area >= 0.0 else -1.0
        px = px_all[x0:x1][None, :]
        py = py_all[y0:y1][:, None]
        # 轴对齐矩形（块 RT 里绝大多数）用区间比较，省掉逐边浮点运算；
        # 结果与下面的“边平面 >= -1e-9”判定逐位一致。
        axis_aligned = all(
            abs(pts[i][0] - pts[(i + 1) % n][0]) <= 1e-9
            or abs(pts[i][1] - pts[(i + 1) % n][1]) <= 1e-9
            for i in range(n))
        if axis_aligned:
            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)
            inside = ((px >= minx - 1e-9) & (px <= maxx + 1e-9)
                      & (py >= miny - 1e-9) & (py <= maxy + 1e-9))
        else:
            inside = np.ones((y1 - y0, x1 - x0), bool)
            for i in range(n):
                ax, ay = pts[i]
                bx, by = pts[(i + 1) % n]
                ex, ey = bx - ax, by - ay
                inside &= (sign * (ex * (py - ay) - ey * (px - ax)) >= -1e-9)
        if inside.any():
            sub = out[y0:y1, x0:x1]
            sub[inside] = 1.0
    return out


def _poly_mask(size: tuple[int, int], quads: list, sx: float, sy: float) -> np.ndarray:
    """把整帧像素坐标的四边形光栅化成低分辨率 float 遮罩。

    默认走 :func:`_raster_texel_centers`（RT 纹素中心 0/1，对齐 APK 的 W/8 Point RT）；
    ``MASK_BIN=0`` 时退回旧的 ``MASK_SS`` 超采样 + BILINEAR 抗锯齿路径（A/B 用）。
    """
    if MASK_BIN:
        return _raster_texel_centers(size, quads, sx, sy)
    w, h = size
    ss = MASK_SS
    if not quads:
        return _zero_mask(w, h)
    im = Image.new("L", (w * ss, h * ss), 0)
    draw = ImageDraw.Draw(im)
    for quad in quads:
        if _degenerate_quad(quad):
            continue
        pts = [(p[0] * sx * ss, p[1] * sy * ss) for p in quad]
        if len(pts) >= 3:
            draw.polygon(pts, fill=255)
    if ss != 1:
        im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# D11 —— 块局部 TEXCOORD0
# ---------------------------------------------------------------------------
#: `Unlit__ActiveBlock.vertex.glsl` 的 41/42/43/44/61 行：五路 UV 全部来自
#: ``in_TEXCOORD0``（**块自己的 0..1 网格**），再各自乘材质的 ``_*_ST``：
#:
#:     vs_TEXCOORD1 = TEXCOORD0 * _DisplaceMap_ST.xy + _DisplaceMap_ST.zw   # 41
#:     vs_TEXCOORD0 = TEXCOORD0                                             # 42
#:     vs_TEXCOORD2 = TEXCOORD0 * _SparkMap_ST.xy  + _SparkMap_ST.zw        # 43
#:     vs_TEXCOORD4 = TEXCOORD0 * _TouchDisplaceMap_ST.xy + .zw             # 44
#:     vs_TEXCOORD5 = TEXCOORD0 * _NoiseMap_ST.xy  + _NoiseMap_ST.zw        # 61
#:
#: `Unlit__BlockCompose.vertex.glsl:27` 同理（``vs_TEXCOORD0 = in_TEXCOORD0``）。
#: 也就是说 ``_DisplaceMap`` / ``_SparkMap`` / ``_NoiseMap`` 的采样坐标是**块局部 uv**
#: （块矩形左下角 = (0,0)、右上角 = (1,1)），与屏幕位置无关 —— 旧实现用全屏 uv
#: ``u=(x+0.5)/W`` 是把官方换成了“整屏一张贴图”，纹理图案会跟着分辨率/块位置跑
#: （D11）。`_ComposeRT`/`_EffectRT`/`_DisabledNormalBlockRT` 等 **RT 采样**仍然用
#: TEXCOORD0 本身（= 屏幕 uv），因为它们绑的就是屏幕对齐的 RT。
_LOCAL_UV_SCALE = 4096.0
_UV_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


@dataclass
class _RTs:
    """一帧的 8 张块 RT（全部 1/8 屏，float32，0..1）。"""

    normal: np.ndarray                     # normalBlockRT     (R)
    subtract: np.ndarray                   # subtractBlockRT   (R)
    dis_normal: np.ndarray                 # disabledNormalBlockRT   (X)
    dis_subtract: np.ndarray               # disabledSubtractBlockRT (X/Y)
    ready_normal: np.ndarray               # …NormalReadyBlockRT     (X)
    ready_subtract: np.ndarray             # …SubtractReadyBlockRT   (X/Y)
    #: appear 但还没进 readyLayer 的块（DisabledBlock 相机看到的那一批）。
    #: 它们不产生屏幕颜色，但会进 composedDisabled（= ActiveBlock 的 ``ready`` 系数）。
    appear_normal: np.ndarray | None = None
    appear_subtract: np.ndarray | None = None
    #: ★ HiddenAfter 淡出权重（1/8 屏，0..1）。块离开 enable 后按
    #: ``1-(t-disable)/(disappear-disable)`` 渐隐：几何仍进 compose（所以要画），
    #: 但合成 alpha 要乘这张图（APK 是 `destroyInterval` 的颜色 lerp）。
    fade_weight: np.ndarray | None = None
    #: ★ 2026-12-06：HiddenAfter 的**平涂淡出掩码**（0..1，已乘权重）。
    #: 淡出中的块回到 disabled layer 做颜色 lerp ⇒ 屏幕上看到的是平涂色渐隐，
    #: 不是带纹理的 ActiveBlock 渐隐（见 block_area.block_groups 的注释）。
    fade_mask: np.ndarray | None = None
    size: tuple[int, int] = field(default=(0, 0))
    #: D11：块局部 TEXCOORD0 的“屏幕 uv”映射（`Unlit__ActiveBlock.vertex.glsl:41-61`）。
    #: `_DisplaceMap`/`_SparkMap`/`_NoiseMap` 的采样坐标都在**块自己的 0..1 网格**里，
    #: 这里存 ``(U, V)`` 两张 (h,w) 图：每个低分辨率像素属于哪个块，就取该块内的归一化坐标；
    #: 不属于任何块（或落在块外）的像素取 Nearest 边界（GL 里这一片是 discard 的，值无意义）。
    local_uv: tuple[np.ndarray, np.ndarray] | None = None


def _local_uv_fields(size: tuple[int, int], quads: list, sx: float, sy: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """把一组四边形（整帧像素坐标）转成 **块局部 uv 场**（u,v 都是 0..1）。

    2026-12-06 重写：旧版按**屏幕 bbox** 做归一化，对**旋转过的块**是错的（uv 梯度
    不沿块自己的两条边，bbox 里四边形外的地方也被赋了 uv）→ 预告层星屑被拉伸/大片
    区域 u,v 几乎不变 → 看起来"没有纹理"。

    本引擎的块 quad 是**旋转矩形**（平行四边形），所以：
        screen = p0 + u*(p1-p0) + v*(p3-p0)
    对 2×2 仿射求逆即可得到每像素的 (u,v)，只在四边形内写入（后写者覆盖，与 GPU 里
    later draw 覆盖一致）。
    """
    w, h = size
    ss = 2
    if not quads:
        zero = np.zeros((h, w), np.float32)
        return zero, zero
    imu = Image.new("F", (w * ss, h * ss), -1.0)
    imv = Image.new("F", (w * ss, h * ss), -1.0)
    for quad in quads:
        if len(quad) < 4:
            continue
        q = [(float(p[0]) * sx * ss, float(p[1]) * sy * ss) for p in quad]
        p0 = np.asarray(q[0], np.float64)
        e1 = np.asarray(q[1], np.float64) - p0      # u 方向
        e2 = np.asarray(q[3], np.float64) - p0      # v 方向
        det = float(e1[0] * e2[1] - e1[1] * e2[0])
        if abs(det) < 1e-9:
            continue
        inv = np.array([[e2[1], -e2[0]], [-e1[1], e1[0]]], np.float64) / det
        xs = [p[0] for p in q]
        ys = [p[1] for p in q]
        x0, x1 = int(math.floor(min(xs))), int(math.ceil(max(xs)))
        y0, y1 = int(math.floor(min(ys))), int(math.ceil(max(ys)))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(w * ss, x1), min(h * ss, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        yy, xx = np.mgrid[y0c:y1c, x0c:x1c]
        rel_x = (xx + 0.5) - p0[0]
        rel_y = (yy + 0.5) - p0[1]
        uu = inv[0, 0] * rel_x + inv[0, 1] * rel_y
        vv = inv[1, 0] * rel_x + inv[1, 1] * rel_y
        inside = (uu >= 0.0) & (uu <= 1.0) & (vv >= 0.0) & (vv <= 1.0)
        if not inside.any():
            continue
        keep = np.where(inside, uu, -1.0).astype(np.float32)
        keepv = np.where(inside, vv, -1.0).astype(np.float32)
        cur_u = np.asarray(imu.crop((x0c, y0c, x1c, y1c)), dtype=np.float32)
        cur_v = np.asarray(imv.crop((x0c, y0c, x1c, y1c)), dtype=np.float32)
        cur_u = np.where(inside, keep, cur_u)
        cur_v = np.where(inside, keepv, cur_v)
        imu.paste(Image.fromarray(cur_u.astype(np.float32), "F"), (x0c, y0c))
        imv.paste(Image.fromarray(cur_v.astype(np.float32), "F"), (x0c, y0c))
    u = np.asarray(imu.resize((w, h), Image.BILINEAR), dtype=np.float32)
    v = np.asarray(imv.resize((w, h), Image.BILINEAR), dtype=np.float32)
    return _clamp01(u), _clamp01(v)

def _rasterize(groups: dict, size: tuple[int, int],
               frame_w: int, frame_h: int) -> _RTs:
    """把 ``block_area._render_blocks_field`` 给的分组画成 1/8 屏 RT。

    分组语义（官方相机分工，见模块 docstring）：

    * ``normal`` / ``subtract``                —— enable 阶段（normal/subtract 相机）
    * ``ready``                                —— appear 阶段（ready 相机 + 也算 disabled 阶段）
    * ``disabled_normal`` / ``disabled_subtract`` —— disable 阶段（disabled 相机）

    ``disabledNormalBlockRT`` / ``disabledSubtractBlockRT`` 由 disabled 相机渲染，
    而 appear 阶段的块同样只被 disabled 相机看到（enable 相机只看 enable 块），
    因此 disabled 阶段 = ``ready`` ∪ ``disabled_*``。
    """
    lw, lh = size
    sx, sy = lw / float(frame_w), lh / float(frame_h)
    ready = groups.get("ready") or []
    #: appear 阶段按 isSubtract 拆成两路（对应 disabledNormalReadyBlockCamera /
    #: disabledSubtractReadyBlockCamera 两台相机）。老调用方只有 ``ready``：
    #: 无法区分时全部归 normal。
    ready_norm_q = groups.get("ready_normal")
    ready_sub_q = groups.get("ready_subtract")
    if ready_norm_q is None and ready_sub_q is None:
        ready_norm_q, ready_sub_q = list(ready), []
    else:
        ready_norm_q = list(ready_norm_q or [])
        ready_sub_q = list(ready_sub_q or [])
    #: enable 阶段只由 normal/subtract 相机渲染（enable 块）。
    #: `. ⚠ 不要把 appear 块并进来`：ハテ t=100 那个“95% 红场”不能用 ——
    #: `_noise_ref_baseline.py` 判定 hate 全程 `no-usable-moment`
    #: （噪域可见与 LevelEffect 生效几乎完全重叠），那帧的红来自 LE 后处理，
    #: 不是噪域；而**唯一干净的 appear 证据**（Desultory t=8，LE 关闭）里
    #: 把 appear 并进 compose 会把该帧误差从 45.95 抬到 60.41（暗红场吃掉
    #: 背景的高 G/B）。见 docs/BLOCK_FIELD_REWRITE.md §8。
    normal = _poly_mask(size, groups.get("normal") or [], sx, sy)
    subtract = _poly_exclusive_mask(size, groups.get("subtract") or [], sx, sy)
    #: ★ HiddenAfter 淡出（APK `PreviewBlockControl.BlockPhase.HiddenAfter` +
    #: `destroyInterval` 颜色淡出协程）：块离开 enable 后仍是**带内部纹理的噪域**在渐隐，
    #: 按权重折进 normal/subtract（权重 = 1-(t-disable)/(disappear-disable)）。
    _fade_n = None
    _fade_s = None
    _fade_w = None
    for _key, _excl in (("fade_normal", False), ("fade_subtract", True)):
        for _item in groups.get(_key) or ():
            if (isinstance(_item, tuple) and len(_item) == 2
                    and isinstance(_item[1], (int, float))):
                _quad, _w = _item
            else:
                _quad, _w = _item, 1.0
            _w = float(_w)
            if _w <= 1e-4:
                continue
            _raw = ((_poly_exclusive_mask if _excl else _poly_mask)(size, [_quad], sx, sy))
            _m = _raw * np.float32(_w)
            _fade_w = _m if _fade_w is None else np.maximum(_fade_w, _m)
            if _excl:
                _fade_s = _raw if _fade_s is None else np.maximum(_fade_s, _raw)
            else:
                _fade_n = _raw if _fade_n is None else np.maximum(_fade_n, _raw)
    # ★ 2026-12-06 实机 13:24：淡出中的块**不再**折进 normal/subtract ——
    # APK 在 HiddenAfter 只是把平涂色 lerp 淡出，屏幕上没有"带纹理的噪域在渐隐"。
    # 它们改由下面的 `fade_mask` 走 preview_fill 的平涂层（带权重）。
    #: disabled 阶段 = 只有 disable 块（disabledNormal/SubtractBlockCamera 看不到
    #: enable/appear 块；appear 块走的是 ready 相机，写 0xD0/0xD8）。
    dis_normal = _poly_mask(size, groups.get("disabled_normal") or [], sx, sy)
    dis_subtract = _poly_exclusive_mask(size, groups.get("disabled_subtract") or [], sx, sy)
    #: 淡出中的块也要算进 disabled 层（composedDisabled = 0xE8 → ready 系数）：
    #: 官方 disabled 相机在 HiddenAfter 期间仍看得到这块，只是颜色在 lerp。
    if _fade_n is not None:
        dis_normal = np.maximum(dis_normal, _fade_n)
    if _fade_s is not None:
        dis_subtract = np.maximum(dis_subtract, _fade_s)
    ready_normal = _poly_mask(size, ready_norm_q, sx, sy)
    ready_subtract = _poly_exclusive_mask(size, ready_sub_q, sx, sy)
    #: appear 但不在 ready 窗口的块：走 disabledLayer（DisabledBlock 材质），
    #: 只进 composedDisabled（0xE8）当 ``ready`` 系数，不直接产生屏幕颜色。
    appear_normal = _poly_mask(size, groups.get("appear_normal") or [], sx, sy)
    appear_subtract = _poly_exclusive_mask(size, groups.get("appear_subtract") or [], sx, sy)
    # D11：块局部 TEXCOORD0 —— 所有 draw 走的四边形并集（顺序：enable → appear → disable，
    # 与 GPU 的 draw order 一致，后写者覆盖）。**默认不再使用**（见 apply_block_field 里
    # `PHI_BLOCK_LOCAL_UV` 钩子）：ActiveBlock 只在全屏 Blit 里用，TEXCOORD0 = 屏幕 uv。
    all_quads = (list(groups.get("subtract") or []) + list(groups.get("normal") or [])
                 + ready_sub_q + ready_norm_q
                 + list(groups.get("disabled_subtract") or [])
                 + list(groups.get("disabled_normal") or []))
    # ★ 2026-12-05 性能：只有 A/B 钩子开着时才需要这张局部 uv 场（默认关）。
    local_uv = None
    if os.environ.get("PHI_BLOCK_LOCAL_UV") == "1" and all_quads:
        local_uv = _local_uv_fields(size, all_quads, sx, sy)
    return _RTs(normal=normal, subtract=subtract,
                dis_normal=dis_normal, dis_subtract=dis_subtract,
                ready_normal=ready_normal, ready_subtract=ready_subtract,
                appear_normal=appear_normal, appear_subtract=appear_subtract,
                size=size, local_uv=local_uv,
                # ★ 2026-12-06 修「横条失效时两侧噪域一起变淡」：
                #   淡出块**不进 ActiveBlock 的整层 alpha**（旧实现把 `_fade_w` 当
                #   `fade_weight` 乘到整层合成 alpha 上，横带一淡出、两侧落在这层里
                #   的噪域被一起削 alpha ⇒ 变淡/发白）。实机 `DisabledBlockShow`
                #   0x1CDF604 只 lerp 该块自己的颜色；块已离开 enabled 层，淡出由
                #   下面 `fade_mask`（带权重）走 preview_fill 平涂层完成。
                fade_weight=None,
                fade_mask=_fade_w)


# ---------------------------------------------------------------------------
# pass 0/1：Unlit/BlockCompose
# ---------------------------------------------------------------------------
def block_compose_pass0(normal: np.ndarray, subtract: np.ndarray,
                        displace: np.ndarray | None, t: float, params: dict) -> np.ndarray:
    """``Unlit/BlockCompose`` pass 0 → composedEnabledBlockRT。

    GLSL（``audit/_shaders/frag/Unlit__BlockCompose.fragment.glsl``）::

        dir  = normalize(_DisplaceDirection.xy)
        A    = _Time.x * _DisplaceSpeed
        tapA = TEX1 + dir*A                     ; dA = tex(_DisplaceMap, tapA).x
        tapB = TEX1 + 0.83*(-dir.y, dir.x)*A     ; dB = tex(_DisplaceMap, tapB).x
        par  = dir*(dA-0.5) + (-dir.y, dir.x)*(dB-0.5)
        uv   = p + par*_DisplaceStrength
        out  = abs(tex(_SubtractBlockRT, uv).x - tex(_NormalBlockRT, uv).x)

    即 **对称差**（不是“大面积减小面积”），边界被流场撕开 → 实机那条破碎边界。
    """
    nh, nw = normal.shape
    speed = float(params.get("ComposeDisplaceSpeed", 2.59))
    strength = float(params.get("ComposeDisplaceStrength", 0.10))
    dirx, diry = _normalize2(params.get("ComposeDisplaceDirection", (0.5, 0.5)))
    if displace is None:
        return np.abs(subtract - normal).astype(np.float32)
    # vs_TEXCOORD1 = TEXCOORD0 * _DisplaceMap_ST（pass 0 的 vertex，见
    # audit/_decomp/_t348_blockcompose_full.txt:20）；真值 (2.13, 1.02)。
    stx, sty = params.get("ComposeDisplaceMapScale", (2.13, 1.02))
    uvx, uvy = _uv_grid(nw, nh)
    t1u, t1v = _scaled_uv_grid(nw, nh, stx, sty)
    # `_Time.x` = t/20（Unity 内置），不是谱面时间本身。
    A = float(t) * TIME_X_SCALE * speed
    d_a = _sample(displace, t1u + dirx * A, t1v + diry * A,
                  nearest=True, wrap="mirror")
    d_b = _sample(displace, t1u + 0.83 * (-diry) * A, t1v + 0.83 * dirx * A,
                  nearest=True, wrap="mirror")
    e_a = d_a - 0.5
    e_b = d_b - 0.5
    parx = dirx * e_a + (-diry) * e_b
    pary = diry * e_a + dirx * e_b
    su = uvx + parx * strength
    sv = uvy + pary * strength
    # _NormalBlockRT / _SubtractBlockRT 是 Point 过滤的 R8 RT。
    # 两张 RT 尺寸相同，索引只算一次。
    xi, yi = _nearest_index(su, sv, "clamp", nw, nh)
    n = normal[yi, xi]
    s = subtract[yi, xi]
    return np.abs(s - n)


def block_compose_pass1(dis_normal: np.ndarray, dis_subtract: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray]:
    """``Unlit/BlockCompose`` pass 1 → composedDisabledBlockRT（两通道）。

    GLSL::

        n  = tex(_DisabledNormalBlockRT, p).x
        s  = tex(_DisabledSubtractBlockRT, p).xy
        out.x = abs(s.x*s.y - n)
        out.y = s.y

    该 pass **没有**流场位移（GLSL 原文里没有采样 ``_DisplaceMap``）。
    """
    x = np.abs(dis_subtract * dis_subtract - dis_normal).astype(np.float32)
    return x, dis_subtract.astype(np.float32)


# ---------------------------------------------------------------------------
# pass 2：Unlit/EdgeMask
# ---------------------------------------------------------------------------
def edge_mask(compose: np.ndarray, edge_size: int = 1,
              effect_scale: int = 2) -> np.ndarray:
    """``Unlit/EdgeMask`` pass 1 → effectRT。

    官方尺寸链（`BlockRender.Start`）：``effectRT = 2 ×`` 块 RT，且是 13 张 RT 里
    **唯一 Bilinear** 的一张；``_DilateTexelSize = (1/effectRT.w, 1/effectRT.h)``
    （`UpdateDilateTexelSize` 0x1D7156C），与 ``edgeSize`` 无关 —— ``edgeSize``
    只控制膨胀迭代次数（`RenderEffects` 0x1D71A00）。

    所以膨胀在 **effectRT 分辨率** 上做（1080p：块 RT 8 px/texel，effectRT 4 px/texel），
    9 tap 步长 = 1 个 effectRT 纹素；``_ComposeRT`` 用 Point 采样，
    ``out = clamp(dilate - compose, 0, 1)``。旧实现在 1/8 屏上按块 RT 纹素膨胀，
    边带宽度差 2 倍（实测参考 1–2 px@720p vs 我们 5–23 px）。
    """
    ec = _upscale(compose, compose.shape[1] * effect_scale,
                  compose.shape[0] * effect_scale, nearest=True)
    out = ec
    for _ in range(max(1, int(edge_size))):
        out = _dilate9(out)
    return _clamp01(out - ec)


def _dilate9(arr: np.ndarray) -> np.ndarray:
    """3×3 max 膨胀（Repeat 边界，等价于 RT 的 Clamp/Repeat 采样）。"""
    if _CV2 is not None and arr.ndim == 2:
        # 3×3 max 与逐 tap np.maximum 完全等价（含 replicate 边界），
        # OpenCV 的实现是单次 SIMD 扫描，比 8 次全图 max 省 ~0.5 ms/帧。
        return _CV2.dilate(arr, _DILATE_KERNEL, borderType=_CV2.BORDER_REPLICATE)
    a = np.pad(arr, 1, mode="edge")
    out = arr
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            out = np.maximum(out, a[dy:dy + arr.shape[0], dx:dx + arr.shape[1]])
    return out


if _CV2 is not None:
    _DILATE_KERNEL = np.ones((3, 3), np.uint8)
else:                                                   # pragma: no cover
    _DILATE_KERNEL = None


# ---------------------------------------------------------------------------
# HSV（HLSL/HC 标准实现，与 GLSL 寄存器序列一致）
# ---------------------------------------------------------------------------
def rgb2hsv(rgb: np.ndarray) -> np.ndarray:
    """[F:236-259] 的 HLSL ``RGBtoHSV``。输入/输出 (...,3)，h/s/v ∈ [0,1]。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    d = maxc - minc
    e = np.float32(1.0e-10)
    # hue（标准 HLSL 写法）
    hue = np.zeros_like(r)
    rc = np.where(d > e, (maxc - r) / (d + e), 0.0)
    gc = np.where(d > e, (maxc - g) / (d + e), 0.0)
    bc = np.where(d > e, (maxc - b) / (d + e), 0.0)
    hue = np.where(maxc == r, bc - gc,
                   np.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    hue = (hue / 6.0) % 1.0
    sat = np.where(maxc > e, d / (maxc + e), 0.0)
    return np.stack([hue, sat, maxc], axis=-1).astype(np.float32)


def _hsv2rgb_hue(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """[F:262-269] 的 hsv2rgb 变体：``lerp(1, clamp(|6*fract(h+off)-3|-1), s)*v``。"""
    t = np.empty(h.shape + (3,), np.float32)
    t[..., 0] = (h + 1.0) % 1.0
    t[..., 1] = (h + 0.666666687) % 1.0
    t[..., 2] = (h + 0.333333343) % 1.0
    t = np.abs(t * 6.0 - 3.0) - 1.0
    t = _clamp01(t)
    rgb = t - 1.0
    rgb = rgb * s[..., None] + 1.0
    return rgb.astype(np.float32)


# ---------------------------------------------------------------------------
# pass 3：Unlit/ActiveBlock 的逐像素数学
# ---------------------------------------------------------------------------
def _displace_field(t: float, params: dict, uvx: np.ndarray, uvy: np.ndarray,
                    w: int, h: int, displace: np.ndarray | None):
    """[F:157-191] 的背景位移场（双 tap `_DisplaceMap` + 6px 马赛克）。

    返回 ``dispAvg, par, p_snap``。
    """
    dirx, diry = _normalize2(params.get("DisplaceDirection", (1.0, 1.0)))
    # [F:161] `A = _Time.x * _DisplaceSpeed`，`_Time.x` = t/20（Unity 内置）。
    A = float(t) * TIME_X_SCALE * float(params.get("DisplaceSpeed", 1.5))
    block = float(params.get("BackgroundPixelScale", 6.0))
    strength = float(params.get("DisplaceStrength", 0.15))
    stx, sty = DISPLACE_ST
    base_u = uvx * stx
    base_v = uvy * sty
    if displace is None:
        zero = np.zeros_like(uvx)
        snap_u, snap_v = _snap(uvx, uvy, w, h, block)
        return zero, (zero, zero), (snap_u, snap_v)
    tap_a_u, tap_a_v = _snap(base_u + dirx * A, base_v + diry * A, w, h, block)
    tap_b_u, tap_b_v = _snap(base_u + (-diry) * A, base_v + dirx * A, w, h, block)
    # BlockNoise1：FilterMode=Point、Wrap=Mirror（_t340_tex_filter.py 实测）。
    d_a = _sample(displace, tap_a_u, tap_a_v, nearest=True, wrap="mirror")
    d_b = _sample(displace, tap_b_u, tap_b_v, nearest=True, wrap="mirror")
    disp_avg = (d_a + d_b) * 0.5
    e_a = d_a - 0.5
    e_b = d_b - 0.5
    par_u = dirx * e_a + (-diry) * e_b
    par_v = diry * e_a + dirx * e_b
    snap_u, snap_v = _snap(uvx, uvy, w, h, block)
    return disp_avg, (par_u * strength, par_v * strength), (snap_u, snap_v)


def active_block(compose: np.ndarray, effect: np.ndarray,
                 ready: np.ndarray, dis_normal: np.ndarray, dis_subtract: np.ndarray,
                 scene_tex: np.ndarray,
                 t: float, params: dict, mats: BlockFieldMaterials,
                 uvx: np.ndarray, uvy: np.ndarray,
                 frame_w: int | None = None, frame_h: int | None = None,
                 local_uv: tuple[np.ndarray, np.ndarray] | None = None,
                 par_mask: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """``Unlit/ActiveBlock`` 片元（[F:132-483]）的 numpy 版。

    参数都是全屏分辨率（块 RT 已按 RT 语义双线性放大）。返回 ``(rgb, alpha)``，
    ``rgb`` 已是线性 0..1 的“源颜色”，最终合成由调用方按
    ``Blend SrcAlpha OneMinusSrcAlpha`` 做。

    ``frame_rgb``：``_SceneColor`` 的上游（整帧 0..1），只用于 spark 的 HSV 调制。

    ``local_uv``：**仅为 A/B 保留**。ActiveBlock 只在 `cmd.Blit(src=None→CameraTarget,
    activeBlockMaterial)` 里用（`BlockRender_RefreshSceneColor.txt` 0x1D71C40/0x1D71C54/
    0x1D71CB8），Blit 的 quad 给的是**屏幕 uv**，所以 `vs_TEXCOORD1 = 屏幕uv * _DisplaceMap_ST`、
    `vs_TEXCOORD2 = 屏幕uv * _SparkMap_ST`。旧 D11 把它改成“块局部 uv”是反向判读
    （见 docs/NOISE_AUDIT_HANDOFF.md §5），只有 ``PHI_BLOCK_LOCAL_UV=1`` 时才走那条路。
    """
    p = params
    fw = int(frame_w if frame_w is not None else uvx.shape[-1])
    fh = int(frame_h if frame_h is not None else uvx.shape[0])
    one = np.float32(1.0)
    # ---- D11：贴图采样坐标 = 块局部 TEXCOORD0（缺省退回屏幕 uv）-------------
    if local_uv is None:
        tuv_x, tuv_y = uvx, uvy
    else:
        tuv_x, tuv_y = local_uv

    # ---- [F:149-156] 覆盖判定 -------------------------------------------------
    # [F:149-151] cover = |dS-dN|*ready + effect + compose - 1e-4 → cover<0 才 discard；
    # [F:155] 只 gate **fill/edge/alpha**（base<=1e-5 时它们写 0），
    # [F:299-307/482] 的白扫光在这道 if **外面**，base<=0 的像素照样加 shine、alpha=0。
    diff_r = np.abs(dis_subtract - dis_normal)                     # |disS - disN|
    # ★ 2026-12-06：白扫光只在 ready 阶段 ⇒ d_shine 直接取 ready
    d_shine = ready                                                  # [F:146] D
    base = effect + compose                                        # [F:148]
    # ★ 2026-12-06：白扫光的可见范围也要用**软掩码**（ready），
    # 否则 discard 边界落在 diff_r 的硬边上 → 扫光比平涂区小一圈。
    cover = np.maximum(diff_r * ready, ready) + base - np.float32(9.99999975e-05)  # [F:149-151]
    in_band = cover >= 0.0
    has_fill = base > np.float32(9.99999975e-05)                   # [F:154-155] 分支门

    # ---- [F:156] edgeI -------------------------------------------------------
    edge_i = effect * np.float32(float(p.get("EdgeOpacity", 0.8)))  # [F:156]

    # ---- [F:157-194] 位移场 + spark + scene ---------------------------------
    # D11：位移场/星屑贴图都吃**块局部** TEXCOORD0（官方 vertex 第 41/43/61 行），
    # 而 _SceneColor 的 snap 马赛克用的是屏幕 uv（[F:186-190] 明确乘 _ScreenParams）。
    disp_avg, (par_u, par_v), (snap_u, snap_v) = _displace_field(
        t, p, tuv_x, tuv_y, fw, fh, mats.displace)
    disp_avg = disp_avg.astype(np.float32)
    # ★ 2026-12-06：appear（未生效）区不做流场扭曲（docs/ISSUE_APPEAR_WARP.md）。
    # 默认把 appear 区的位移场**冻结在 t=0**：颗粒幅度保留（HF 不塌），但纹理不会被
    # 流场逐帧推动 —— 实机未生效区有颗粒、却没有这种扭曲。
    #   PHI_APPEAR_PAR=1 → 旧行为（每帧动画位移场，扭曲）
    #   PHI_APPEAR_PAR=2 → appear 完全不吃位移场（par=0）
    _par_mode = os.environ.get("PHI_APPEAR_PAR", "2")
    if par_mask is not None and _par_mode != "1":
        _pm = np.asarray(par_mask, np.float32)
        if _par_mode == "2":
            par_u = par_u * _pm
            par_v = par_v * _pm
        else:
            _da0, (pu0, pv0), _ = _displace_field(
                0.0, p, tuv_x, tuv_y, fw, fh, mats.displace)
            _keep = _pm > np.float32(0.5)
            par_u = np.where(_keep, par_u, pu0)
            par_v = np.where(_keep, par_v, pv0)
            disp_avg = np.where(_keep, disp_avg, _da0.astype(np.float32))

    fill_col = np.asarray(p.get("FillColor", (0.7132, 0.2355, 0.2355)), np.float32)
    tint = np.asarray(p.get("SparkTint", (1.0, 0.285, 0.285)), np.float32)
    opacity = np.float32(float(p.get("SparkMapOpacity", 5.69)))
    spark_v_tex = (np.zeros((fh, fw), np.float32) if mats.spark is None
                   else _sample(mats.spark,
                                tuv_x * SPARK_ST[0] + par_u * float(p.get("SparkDisplaceIntensity", 2.39)),
                                tuv_y * SPARK_ST[1] + par_v * float(p.get("SparkDisplaceIntensity", 2.39)),
                                nearest=True, wrap="repeat"))
    # `_SceneColor`：屏幕 1/3、Point 采样（RT 语义）；坐标走**屏幕 uv** 的马赛克
    # ★ 2026-12-06 修「噪域右边缘出现左侧长条/键的像」（Petrichor IN 谱 66.63，
    #   combo 472→473）：`_SceneColor` 的采样坐标 = 6px 马赛克 uv + `par*_DisplaceStrength`
    #   （APK `Unlit__ActiveBlock.fragment.glsl` F:186-195：先 `floor` 马赛克，再
    #   `u_xlat1.xy * _DisplaceStrength + u_xlat15.xz`，最后 `texture(_SceneColor, ...)`），
    #   在屏幕边缘 `uv + par` 会越过 0..1。`sceneColorRT` 是 `CreateRenderTexture` 建出来的
    #   RenderTexture（`_t340_rt_args.txt`：只把第 5 参写 `Texture::set_filterMode`，
    #   **没有 set_wrapMode**）⇒ Unity `RenderTexture` 的默认 WrapMode 是
    #   **Clamp**，越界时取边缘纹素；旧实现用 `_sample()` 的默认 `wrap="repeat"`
    #   （`fract`）→ 右边缘越界的那一条会绕回**左边缘**的整帧拷贝，
    #   看起来就是"噪域右侧多了一条左侧长条/键的像"。改 clamp 后与 APK 的
    #   RenderTexture 默认 WrapMode 一致；GL 侧 `scene_pt()` 同步改成 clamp
    #   （旧代码同样是 `fract`，所以这一条在 CPU / GL 两条路径上都存在）。
    show_u, show_v = _snap(uvx, uvy, fw, fh, float(p.get("BackgroundPixelScale", 6.0)))
    scene = _sample(scene_tex, show_u + par_u, show_v + par_v,
                    nearest=True, wrap="clamp")
    # [F:234-283]：`l = dispAvg*spark*_SparkTint*_SparkMapOpacity`。
    # **l==0 的像素有闭式解**（代进 [F:269-283] 化简）：
    #     S2 = clamp( max(0, 2*scene-1) )            ← 与逐行公式逐位等价
    # 而 _SparkMap 是稀疏白点图，绝大多数像素 l==0 → 只对 l>0 的像素跑 HSV 全式，
    # 既保持公式一致又把整帧的 6 次 (H,W,3) 运算降成 1 次。
    lmax = None
    s2 = np.clip(2.0 * scene - 1.0, 0.0, 1.0)
    mask = (spark_v_tex > 0.0) & (disp_avg > 0.0)
    if mask.any():
        flat = mask.reshape(-1)
        sel_px = scene.reshape(-1, 3)[flat]
        lay_px = ((spark_v_tex * disp_avg).reshape(-1)[flat])[:, None] * tint * opacity  # [F:234-236]
        hsv = rgb2hsv(sel_px)                                          # [F:236-259]
        shift = np.float32(float(p.get("SparkHueShiftAmount", 0.2)))
        hh = lay_px[:, 0] * shift + np.abs(hsv[:, 0])                  # [F:259]
        ss = lay_px[:, 1] * shift + hsv[:, 1]                          # [F:260]
        vv = lay_px[:, 2] * shift + hsv[:, 2]                          # [F:261]
        rgb_h = _hsv2rgb_hue(hh, ss, vv)                               # [F:262-269]
        m = rgb_h * vv[:, None]                                        # [F:269]
        two = m + m                                                    # [F:270]
        a10 = lay_px * two                                             # [F:271]
        b7 = (one - vv[:, None] * rgb_h) * 2.0                         # [F:272-273]
        dv = one - lay_px                                              # [F:274]
        dv2 = one - b7 * dv                                            # [F:275]
        sel = m >= np.float32(0.5)                                     # [F:276-280]
        res = np.where(sel, dv2 - two * lay_px, 0.0) + a10             # [F:281-282]
        s2.reshape(-1, 3)[flat] = _clamp01(res)                        # [F:283]

    # ---- [F:284-291] fill + edge --------------------------------------------
    blend_i = np.float32(float(p.get("DisplaceBlendIntensity", 0.411)))
    fill = fill_col[None, None, :] - disp_avg[..., None] * blend_i      # [F:284]
    fs = np.float32(float(p.get("FillStrength", 0.667)))
    col = fill + (s2 - fill) * fs                                       # [F:285-286]
    col = col * compose[..., None]                                      # [F:287]
    # ★ 2026-12-06：appear（未生效）区的颗粒改用 `_NoiseMap`（FD_Noise_00000，256²）
    # 而不是 scene 派生的 `s2` —— 后者会把背景结构（经 6× 像素化 + 对比拉伸）搬进
    # 未生效区，看起来像"静态扭曲的像素画"（实机报）。
    if (par_mask is not None and mats.noise is not None
            and os.environ.get("PHI_APPEAR_NOISE", "0") != "0"):
        _ap_px = (np.asarray(par_mask, np.float32) < np.float32(0.5))
        if _ap_px.any():
            _uvk = np.float32(float(os.environ.get("PHI_APPEAR_GRAIN_UV", "6.0")))
            _fillg = np.float32(float(os.environ.get("PHI_APPEAR_FILL_GAIN", "0.46")))
            _spkg = np.float32(float(os.environ.get("PHI_APPEAR_SPARK_GAIN", "0.0")))
            _spk = ((_sample(mats.spark, uvx * _uvk, uvy * _uvk,
                             nearest=True, wrap="repeat")
                     if mats.spark is not None else np.zeros_like(uvx)))
            # 暗红底 + 细密亮点（与 Unlit/DisabledBlock 的 fill + spark 同构）
            _ap_col = compose[..., None] * (
                fill_col[None, None, :] * _fillg
                + _spk[..., None] * _spkg * np.asarray(
                    p.get("DisabledSparkTint", (0.3113, 0.0778, 0.0778)),
                    np.float32)[None, None, :])
            col = np.where(_ap_px[..., None], _ap_col, col)
    edge_col = np.asarray(p.get("EdgeColor", (1.0, 0.3302, 0.3302)), np.float32)
    col = edge_col[None, None, :] * edge_i[..., None] + col             # [F:288]
    # [F:289-290] tSDF = 0（无触摸）→ 不乘闪光增益

    alpha = compose * np.float32(float(p.get("FillOpacity", 0.667))) + edge_i   # [F:291]

    # ---- [F:298-306 / 481-482] 白扫光（ReadyBlock shine）--------------------
    # 这一支在 [F:155] 的 fill 分支**之外**：只要 cover>=0 就加到输出上，
    # 此时 alpha=0（[F:297] else 分支）→ 在 premul 混合下是 **add** 白扫光。
    # [F:305] 先乘一次 d_shine、[F:482] 再乘一次 → 总量 ∝ d_shine²。
    k = math.sin(float(t) * float(p.get("ShineSpeed", 37.9))) * 0.5 + 1.0
    shine_col = np.asarray(p.get("ShineColor", (1.0, 1.0, 1.0)), np.float32)
    shine_scale = np.float32(float(p.get("ShineBrightness", 0.12)) * k)
    shine = shine_col[None, None, :] * shine_scale * d_shine[..., None]  # [F:299-304]
    shine_rgb = shine * d_shine[..., None]                              # [F:481-482]
    col = col * has_fill[..., None]                                     # [F:293-297] else 分支 = 0
    rgb = col + shine_rgb

    # ---- [F:132-135] 16:9 裁边 discard（vs_TEXCOORD6 = Sy*8/9/Sx）----------
    # discard 条件: -|p.x-0.5| + S.y*0.888888896/S.x < 0  →  |px-W/2| > 0.8889*H
    half_px = np.abs(uvx - 0.5) * float(fw)
    keep = half_px < (float(fh) * 0.888888896)
    keep = in_band & keep
    edge_i = edge_i * has_fill                                          # [F:157] 只在 fill 分支里算
    alpha = _clamp01(alpha * has_fill)

    rgb *= keep[..., None]                     # discard 区 rgb 必须为 0
    alpha = _clamp01(alpha * keep)
    return rgb.astype(np.float32, copy=False), alpha.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# 预告 / 失效阶段的「淡红」（Unlit/DisabledBlock 的 fill）
# ---------------------------------------------------------------------------
def preview_fill(frame: np.ndarray, mask: np.ndarray, t: float, params: dict,
                 mats: BlockFieldMaterials,
                 uv0: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """把 appear / disable 阶段的块画成**半透明淡红 + 内部运动的星屑纹理**。

    `Unlit/DisabledBlock` 片元（``audit/_shaders/frag/Unlit__DisabledBlock.fragment.glsl``）::

        c   = tex(_ComposeRT, uv0).x;  if (c < 1e-4) discard;
        A   = _Time.x * _DisplaceSpeed                      # _Time.x = t/20
        dir = normalize(_DisplaceDirection.xy)              # (1,1)
        uv2 = uv0*_DisplaceMap_ST ; uv3 = uv0*_SparkMap_ST  # 顶点里算好
        dA  = tex(_DisplaceMap, uv2 + A*dir).x
        dB  = tex(_DisplaceMap, uv2 + A*(-dir.y, dir.x)).x
        mid = (dA + dB) * 0.5
        par = dir*(dA-0.5) + (-dir.y,dir.x)*(dB-0.5)
        spark = tex(_SparkMap, uv3 + par*_SparkDisplaceIntensity).x
        out.rgb = c * (spark*_SparkTint*mid*_SparkMapOpacity + _FillColor*_FillOpacity)
        out.a   = vertexColor.a

    ★ 2026-12-05：``uv0`` 必须是**块本地 uv**（每个块各自 0..1），不是屏幕 uv ——
    shader 的 ``vs_TEXCOORD0`` 就是 mesh 的本地 TEXCOORD0，所以同一个块内的纹理
    会随块一起平移/缩放；用屏幕 uv 会让所有块共用同一张图案（实机表现出的"预告内部
    纹理跟游戏不一样"）。``uv0=None`` 时退回屏幕 uv（仅历史兼容）。
    """
    h, w = mask.shape
    if uv0 is not None:
        ux, uy = uv0
        if ux.shape != (h, w):
            ux = _upscale(ux, w, h, nearest=True)
            uy = _upscale(uy, w, h, nearest=True)
    else:
        ux, uy = _uv_grid(w, h)
    a = (mask * np.float32(float(params.get("DisabledFillOpacity", 0.40))))[..., None]
    fill = np.asarray(params.get("DisabledFillColor", (0.497, 0.1377, 0.1377)),
                      np.float32) * np.float32(255.0)
    disp = np.zeros_like(mask)
    if mats.displace is not None:
        dirx, diry = _normalize2(params.get("DisplaceDirection", (1.0, 1.0)))
        A = float(t) * TIME_X_SCALE * float(params.get("DisabledDisplaceSpeed", 0.30))
        stx, sty = DISABLED_DISPLACE_ST
        u2x = ux * np.float32(stx)
        u2y = uy * np.float32(sty)
        d_a = _sample(mats.displace, u2x + dirx * A, u2y + diry * A,
                      nearest=True, wrap="mirror")
        d_b = _sample(mats.displace, u2x - diry * A, u2y + dirx * A,
                      nearest=True, wrap="mirror")
        disp = (d_a + d_b) * np.float32(0.5)
        par_x = dirx * (d_a - np.float32(0.5)) + (-diry) * (d_b - np.float32(0.5))
        par_y = diry * (d_a - np.float32(0.5)) + dirx * (d_b - np.float32(0.5))
    else:
        par_x = par_y = np.zeros_like(mask)
    if mats.spark is not None and float(disp.max(initial=0.0)) > 0.0:
        stx, sty = DISABLED_SPARK_ST
        inten = np.float32(float(params.get("DisabledSparkDisplaceIntensity",
                                            DISABLED_SPARK_DISPLACE)))
        spark = _sample(mats.spark,
                        ux * np.float32(stx) + par_x * inten,
                        uy * np.float32(sty) + par_y * inten,
                        nearest=True, wrap="repeat")
        tint = np.asarray(params.get("DisabledSparkTint", (0.3113, 0.0778, 0.0778)),
                          np.float32)
        opacity = np.float32(float(params.get("DisabledSparkMapOpacity", 3.5)))
        add = (disp * spark * opacity)[..., None] * tint[None, None, :]
    else:
        add = np.zeros(mask.shape + (3,), np.float32)
    col = (fill[None, None, :] + add * np.float32(255.0))
    out = frame.astype(np.float32) * (1.0 - a) + col * a
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------
def apply_block_field(frame: np.ndarray, t: float, groups: dict,
                      materials: BlockFieldMaterials | None = None,
                      *, scene_frame: np.ndarray | None = None,
                      blend: str | None = None) -> np.ndarray:
    """把噪域按官方 4 路 RT 语义合成到 ``frame``（RGB uint8），返回新数组。

    签名与旧版一致（第 4 个位置参数仍是 ``materials``），调用方不需要改。
    新增的关键字参数 ``scene_frame`` 只在“噪域挪到帧末”时才需要：官方
    ``sceneColorRT`` 是**带音符/UI 的整帧**的 1/8 副本；当前调用点（音符之前）
    只能拿到背景，所以缺省用 ``frame`` 本身。
    """
    mats = materials or load_materials()
    p = mats.params
    h, w = frame.shape[:2]

    if os.environ.get("PHI_BLOCK_IMPL") == "legacy":        # A/B 回退钩子
        return apply_block_field_legacy(frame, t, groups, mats)

    lw = max(8, int(round(w / float(LOW_SCALE))))
    lh = max(8, int(round(h / float(LOW_SCALE))))

    rts = _rasterize(groups, (lw, lh), w, h)

    def _any(a) -> bool:
        return a is not None and bool(np.any(a))

    if not (_any(rts.normal) or _any(rts.subtract) or _any(rts.dis_normal)
            or _any(rts.dis_subtract) or _any(rts.ready_normal)
            or _any(rts.ready_subtract) or _any(rts.appear_normal)
            or _any(rts.appear_subtract)):
        return frame.copy()

    # ---- 预告 / 失效：先铺半透明淡红（DisabledBlock fill）--------------------
    zeros = np.zeros_like(rts.dis_normal)
    #: ★ 2026-12-05 修：`preview` 是**屏幕可见**的那层淡红，对应官方
    #: ``Unlit/DisabledBlock`` 的 ``emitMask = tex(_ComposeRT, p).x``
    #: （materials.json 里 DisabledBlock 只绑了 `_ComposeRT` 一个 RT 槽）。
    #: ``_ComposeRT`` = composedEnabledBlockRT = ``abs(subtractRT - normalRT)``，
    #: 只由 **enable** 块（normal/subtractBlockCamera）写入；appear 阶段的块写的是
    #: …ReadyBlockRT（0xD0/0xD8），**不在这里**。
    #: 旧实现把 ``appear_normal/appear_subtract`` 也算进 preview，等于把 ReadyBlock
    #: 那层提前搬到屏幕上：Ametrine AT 的 #1/#7（appear=64.0 / enable=64.67）在
    #: t=60~61 处于 appear，于是左边被涂出一条"淡红噪域"竖带 —— 画面上看到的噪域就
    #: 从整屏退化成几条竖/横带。appear 块仍进下面的 ``dis_all_*``（当 ReadyBlock
    #: 白扫光系数），那部分不动。
    preview_low = np.maximum.reduce([
        rts.ready_normal, rts.ready_subtract,
        rts.dis_normal, rts.dis_subtract,
        rts.appear_normal if rts.appear_normal is not None else zeros,
        rts.appear_subtract if rts.appear_subtract is not None else zeros])
    # ★ 2026-12-06 18:5x：失效态（`disable<=now<disappear`）现在也走这一层（平涂淡红 +
    # 星屑），与 appear 同一套外观、**不带权重**（实机没有淡出，见 block_area.block_groups）。
    # `fade_mask` 只在 A/B 钩子 `PHI_BLOCK_FADE=1` 时非空。
    if getattr(rts, "fade_mask", None) is not None:
        preview_low = np.maximum(preview_low, rts.fade_mask)
    base = frame

    # ---- pass 0/1/2（块 RT 分辨率 = 1/8 屏）----------------------------------
    # ★ 2026-12-06：appear 块按权重并入 enabled 掩码（实机确认未生效区也有颗粒，
    # 且颗粒尺度/强度和生效区一致 ⇒ 它是同一条 ActiveBlock 填充路径，只是 compose<1）。
    # 实测：**当时未生效区没有任何纹理，就是纯色** ⇒ appear 不并入
    # enabled 掩码（默认 0）；未生效区由下面的 `preview_fill` 平涂淡红层负责。
    # 设 `PHI_APPEAR_COMPOSE=0.667`（= 材质 `_FillOpacity`）可回到 §14 的"同一条纹理"。
    _ap_env = os.environ.get("PHI_APPEAR_COMPOSE", "0")
    try:
        _ap = float(_ap_env)
    except (TypeError, ValueError):
        _ap = 0.0
    compose_low = block_compose_pass0(rts.normal, rts.subtract, mats.displace, t, p)
    if _ap > 0.0:
        # appear 用**未位移**的掩码叠加（否则它自己的边缘会被位移场撕成锯齿 ——
        # 实机报"边缘变粗糙"）。
        _ap_mask = np.zeros_like(compose_low)
        if rts.appear_normal is not None:
            _ap_mask = np.maximum(_ap_mask, rts.appear_normal)
        if rts.appear_subtract is not None:
            _ap_mask = np.maximum(_ap_mask, rts.appear_subtract)
        compose_low = np.clip(compose_low + np.float32(_ap) * _ap_mask,
                              np.float32(0.0), np.float32(1.0))
    # ★ 描边环（effectRT）只按**真正生效**的掩码算：未生效块并入 compose 是为了拿到
    # 同一套填充+颗粒，但它不该有自己的亮的描边环（否则未生效区边缘会多一圈亮红、
    # 且被位移场撕成锯齿 —— 实机报"边缘变粗糙"）。
    compose_act = block_compose_pass0(rts.normal, rts.subtract, mats.displace, t, p)
    # ★ 2026-12-06 实机：**白扫光只在 ready 阶段**（`enableTime - readyDur <= t < enableTime`）。
    # 所以 `d_shine` 直接用 ready 掩码（15/16 层：disabledNormalReadyBlockCamera /
    # disabledSubtractReadyBlockCamera），**不再**把 appear / disabled / fade 并进来。
    # 用与平涂层同一张覆盖率掩码 + 同一种 bilinear 放大 ⇒ 扫光与平涂四条边完全对齐。
    ready_only_low = np.maximum(rts.ready_normal, rts.ready_subtract)
    #: 真实 disabled 掩码：**只**给 `diff_r`/`cover`（discard 判据）用，不再决定白扫光。
    dis_all_n = rts.dis_normal
    dis_all_s = rts.dis_subtract
    if rts.appear_normal is not None:
        dis_all_n = np.maximum(dis_all_n, rts.appear_normal)
    if rts.appear_subtract is not None:
        dis_all_s = np.maximum(dis_all_s, rts.appear_subtract)
    dis_all_n = np.maximum(dis_all_n, rts.ready_normal)
    dis_all_s = np.maximum(dis_all_s, rts.ready_subtract)
    if getattr(rts, "fade_mask", None) is not None:
        dis_all_n = np.maximum(dis_all_n, rts.fade_mask)
        dis_all_s = np.maximum(dis_all_s, rts.fade_mask)
    effect_low = edge_mask(compose_act, int(p.get("EdgeSize", 1)), effect_scale=2)

    # ---- 升采样成 ActiveBlock 的「全屏 RT 采样结果」（块 RT 全是 Point）-------
    compose = _upscale(compose_low, w, h, nearest=True)
    # ★ 2026-12-07 定案（GLSL 取证，见 docs/NOISE_EDGE_BILINEAR_20261207.md §7）：
    #   `_EffectRT` 虽然**创建成** Bilinear（13 张里唯一，`Start` 0x1D70A2C-0x1D70A44
    #   `mov w4,#1` + `lsl w20,w20,#1`），但 ActiveBlock.fragment 取样前先
    #       uv * _EffectRT_TexelSize.zw → floor → +0.5 → * TexelSize.xy
    #   把坐标**吸附到 effectRT 纹素中心**（GLES3 反编译第 209-213 行），双线性在中心点上
    #   退化为 Point ⇒ 描边实际是 **nearest**：4 px 厚（1/4 屏纹素）、路径量化到 4 px 网格。
    #   所以默认 nearest（= 旧行为，也是 APK 行为）；`PHI_EFFECT_LINEAR=1` 才走 4 px 软 ramp
    #   （纯 A/B，不是 APK 行为）。
    effect = _upscale(effect_low, w, h,
                      nearest=os.environ.get("PHI_EFFECT_LINEAR") != "1")
    # 白扫光掩码 = ready 覆盖率。
    # ★ 2026-12-07 D15 定案：`BlockRender.Start` 的 13 张 RT 里 **12 张 filter=0(Point)**
    #   （`0x1D7092C..0x1D70A78` 全部 `mov w4,wzr`；只有 effectRT 是 Bilinear，且被
    #   `floor→+0.5` 吸附回纹素中心，见 §8-3）⇒ APK 里所有掩码采样都是 **nearest**。
    #   旧实现的 `nearest=False`（"bilinear 消 8 px 台阶"）是自造柔化，与 APK 不符，已删。
    ready = _upscale(ready_only_low, w, h, nearest=True)
    # `diff_r` / `cover`（discard 判据）仍用真实 disabled 掩码；`d_shine` 直接用 ready
    # （见 `active_block` 里的说明），否则 appear/失效段也会亮。
    dis_normal = _upscale(dis_all_n, w, h, nearest=True)
    dis_subtract = _upscale(dis_all_s, w, h, nearest=True)

    # ---- 预告/失效层：淡红（DisabledBlock fill）-----------------------------
    # 2026-12-06 实机确认：实机 appear 阶段**有**淡红，但比我们最初那版淡；
    # 且"缝隙那种半强度颜色更对" ⇒ 淡红要保留、但**不能漏进生效噪域**。
    # 旧的"先铺满 → 噪域再以 alpha=0.667 压上去"会让 33% 淡红透出，噪域本体红度
    # 60.2（APK 单层推导 40.6）→ 实机表现出的"噪域偏红"。这里改成：淡红层只在
    # `compose==0`（生效掩码之外）铺。
    # `PHI_PREVIEW_FILL=0` 关掉淡红层；`=force` 用旧的"先铺满"行为。
    _pv_mode = os.environ.get("PHI_PREVIEW_FILL", "1")
    if (_pv_mode != "0"
            and float(preview_low.max(initial=0.0)) > 1e-4):
        _pv_quads = []
        for _k in ("disabled_normal", "disabled_subtract", "ready_normal",
                   "ready_subtract", "appear_normal", "appear_subtract",
                   "fade_normal", "fade_subtract"):
            _pv_quads.extend(q if not (isinstance(q, tuple) and len(q) == 2
                                       and isinstance(q[1], (int, float))) else [q[0]]
                             for q in (groups.get(_k) or ()))
        _uv_full = os.environ.get("PHI_PREVIEW_UV_FULL", "0") == "1"
        # ★ 2026-12-06 实测「不活跃噪域的碎屑纹理有点像是拉伸了，噪域变化会随着
        #   拉伸」：预告/失效层的星屑贴图原来按**块本地 uv**（每块各自 0..1）采样，
        #   于是浮点块被拉成宽而扁的四边形时，`_SparkMap` 的 v 方向被压到 1/10
        #   以下（1.2 tile / 30 px）→ 圆点被横向拉成长条，且随块缩放逐帧变形。
        #   实机取证（实机 720p 原始截图 `_decomp/_t620/rec/dev_Desultory_t146.70.png`，
        #   AT 的 appear 小矩形块）：块只有 ~140×70 px，星屑**仍是 ~3 px 的点**
        #   （128² 贴图 × 3 tile ÷ 1280 px ≈ 3.3 px/texel）⇒ 屏幕可见的那层淡红+星屑
        #   走的是 **ActiveBlock 全屏 Blit 的屏幕 uv**（`in_TEXCOORD0` = 屏幕 uv），
        #   不是 DisabledBlock 的块本地 uv（那层只写 RT 掩码、不上屏）。
        #   所以这里改成**屏幕 uv**（与生效噪域同一套），纹理密度恒定、跟着块拉伸的
        #   现象消失。`PHI_PREVIEW_BLOCK_UV=1` 可退回块本地 uv 做 A/B。
        _pv_block_uv = os.environ.get("PHI_PREVIEW_BLOCK_UV", "0") == "1"
        if _pv_block_uv:
            _pv_uv = _local_uv_fields(
                (w, h) if _uv_full else (lw, lh), _pv_quads,
                float(w) / float(w) if _uv_full else float(lw) / float(w),
                float(h) / float(h) if _uv_full else float(lh) / float(h))
        else:
            _pv_uv = None          # preview_fill 内部退回 `_uv_grid(w, h)` = 屏幕 uv
        # ★ 2026-12-06 实机：**全填满** —— ready / 未生效 / 失效的整块四边形都铺半透明
        # 淡红（背景 60% 透出），不再按 `compose<=1e-4` 把生效区挖掉。
        # ★ 2026-12-07 D15：掩码 RT 全是 Point（见上 `ready` 处的取证）⇒ nearest 放大，
        #   不再自造 bilinear 消台阶（APK 的填充边界就是 8 px 台阶）。
        _pv_mask = _upscale(preview_low, w, h, nearest=True)
        base = preview_fill(frame, _pv_mask, t, p, mats, uv0=_pv_uv)

    shine_mask = ready
    if (float(compose.max(initial=0.0)) <= 1e-4
            and float(effect.max(initial=0.0)) <= 1e-4
            and float(shine_mask.max(initial=0.0)) <= 1e-4):
        return base

    # appear 区不参与流场扭曲：`_par_mask` = 真正生效掩码（0/1）
    _par_mask = None
    if _ap > 0.0 and os.environ.get("PHI_APPEAR_PAR", "2") != "1":
        _par_mask = (_upscale(compose_act, w, h, nearest=True)
                     > np.float32(1e-4)).astype(np.float32)

    # ---- ActiveBlock --------------------------------------------------------
    src = base if scene_frame is None else scene_frame
    src_f = np.asarray(src, dtype=np.float32) / 255.0
    # _SceneColor = 整帧的 **Screen/6** 拷贝（`Start` 0x1D708C4 区：魔数 0x2AAAAAAB
    # = 1/6 × Screen::get_width()，`FilterMode.Point`）。`PHI_SCENE_SCALE` 切换 3/6。
    sw = max(4, int(round(w / float(SCENE_SCALE))))
    sh = max(4, int(round(h / float(SCENE_SCALE))))
    # 下采样过滤方式：APK 走 `cmd.Blit` 默认 blit（源 RT 是 Bilinear）⇒ linear；
    # 旧实现是 Point。`PHI_SCENE_FILTER=linear|point`（默认 point = 现有输出行为）。
    if os.environ.get("PHI_SCENE_FILTER", "point") == "linear":
        scene_tex = _downscale_linear(src_f, sw, sh)
    else:
        scene_tex = _downscale_point(src_f, sw, sh)
    uvx, uvy = _uv_grid(w, h)
    # ---- 只对「真要画」的 bbox 跑 ActiveBlock 的逐像素数学 --------------------
    drawf = ((compose > np.float32(1e-4)) | (effect > np.float32(1e-4))
             | (shine_mask > np.float32(1e-4)))
    if not drawf.any():
        return base
    # ★ 2026-12-05 性能：噪域通常只占屏幕几个百分点，而旧实现按**包围盒**跑全屏
    #   逐像素数学（Petrichor t=41 两片角楔 → 包围盒=整屏 → 1.2 s/帧）。
    #   这里对稀疏帧改成**按非零像素扁平索引**只算这些像素（结果逐位一致）。
    #: ★ HiddenAfter 淡出权重（1/8 屏 → 全屏 nearest），乘在合成 alpha 上。
    _fw_full = None
    if getattr(rts, "fade_weight", None) is not None:
        _fw_full = _upscale(rts.fade_weight, w, h, nearest=True)
    flat_idx = np.flatnonzero(drawf.ravel())
    if flat_idx.size <= int(0.65 * drawf.size):
        out = base.copy()
        rv = out.reshape(-1, 3)
        rgb, alpha = active_block(compose.ravel()[flat_idx], effect.ravel()[flat_idx],
                                  ready.ravel()[flat_idx], dis_normal.ravel()[flat_idx],
                                  dis_subtract.ravel()[flat_idx], scene_tex, t, p, mats,
                                  uvx.ravel()[flat_idx], uvy.ravel()[flat_idx],
                                  frame_w=w, frame_h=h,
                                  par_mask=(None if _par_mask is None
                                            else _par_mask.ravel()[flat_idx]))
        if _fw_full is not None:
            alpha = alpha * _fw_full.ravel()[flat_idx]
        rv[flat_idx] = _blend(rv[flat_idx], rgb, alpha, _resolve_blend(blend))
        return out
    ys, xs = np.nonzero(drawf)
    if ys.size == 0:
        return base
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sl = np.s_[y0:y1, x0:x1]
    # D11 仅为 A/B 保留：PHI_BLOCK_LOCAL_UV=1 时回到「块局部 uv」（默认屏幕 uv）
    local_uv = None
    if (os.environ.get("PHI_BLOCK_LOCAL_UV") == "1"
            and rts.local_uv is not None):
        to_local = (lambda arr: _upscale(arr, w, h, nearest=True)[sl])
        local_uv = (to_local(rts.local_uv[0]), to_local(rts.local_uv[1]))
    rgb, alpha = active_block(compose[sl], effect[sl], ready[sl], dis_normal[sl],
                              dis_subtract[sl], scene_tex, t, p, mats,
                              uvx[sl], uvy[sl], frame_w=w, frame_h=h,
                              local_uv=local_uv,
                              par_mask=(None if _par_mask is None else _par_mask[sl]))
    out = base.copy()
    if _fw_full is not None:
        alpha = alpha * _fw_full[sl]
    out[sl] = _blend(base[sl], rgb, alpha, _resolve_blend(blend))
    return out


#: 最终合成模型。官方材质 ``_SrcBlend=1(One) / _DstBlend=0(Zero)``
#: （``assets/block/materials.json::ActiveBlock``）→ ``Blend One Zero`` = 不透明
#: 覆写；但 ``BlockRender_RefreshSceneColor`` 的 ``CommandBuffer.Blit`` 走的是
#: 材质本身的 pass 状态（本仓库没有 shader ``m_State`` 转储），所以三种候选都用
#: 同一份 ``(rgb, alpha)``：``opaque``/``premul``/``alpha``。默认值见
#: ``docs/BLOCK_FIELD_REWRITE.md`` §6 的像素证据判定；可用环境变量
#: ``PHI_BLOCK_BLEND`` 临时 A/B。
BLEND_MODES = ("opaque", "premul", "alpha")
DEFAULT_BLEND = "premul"


def _resolve_blend(mode: str | None = None) -> str:
    if mode is None:
        mode = os.environ.get("PHI_BLOCK_BLEND") or DEFAULT_BLEND
    mode = str(mode).strip().lower()
    return mode if mode in BLEND_MODES else DEFAULT_BLEND


def _blend(frame: np.ndarray, rgb: np.ndarray, alpha: np.ndarray,
           mode: str) -> np.ndarray:
    """把 ``(rgb 0..1, alpha)`` 按 blend 模型合到 ``frame``（uint8）上。"""
    if mode == "opaque":
        # Blend One Zero：只有 alpha>0 的片元写颜色（其余片元被 discard）
        out = np.where((alpha > 1e-4)[..., None], rgb * 255.0, frame.astype(np.float32))
    elif mode == "alpha":
        # Blend SrcAlpha OneMinusSrcAlpha
        out = rgb * 255.0 * alpha[..., None] + frame.astype(np.float32) * (1.0 - alpha[..., None])
    else:
        # Blend One OneMinusSrcAlpha（预乘）
        out = rgb * 255.0 + frame.astype(np.float32) * (1.0 - alpha[..., None])
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_block_field_scene(frame: np.ndarray, t: float, groups: dict,
                            scene_frame: np.ndarray | None = None,
                            materials: BlockFieldMaterials | None = None
                            ) -> np.ndarray:
    """显式版本：``_SceneColor`` 可以来自另一帧（挪到 AfterEverything 时用整帧）。"""
    return apply_block_field(frame, t, groups, materials, scene_frame=scene_frame)


# ---------------------------------------------------------------------------
# GPU 路径：把「低分辨率 RT 链」留在 CPU（很便宜），只把 ActiveBlock 的
# 逐像素数学交给 GLSL（`gl_backend._draw_block_field`）。
# ---------------------------------------------------------------------------
def gpu_inputs(t: float, groups: dict, width: int, height: int,
               materials: BlockFieldMaterials | None = None) -> dict | None:
    """返回 GLSL 需要的低分辨率输入（1/8 屏）与 uniform 值；无块时返回 ``None``。

    与 :func:`apply_block_field` 的低分辨率段**逐行对应**（同一组函数算出来的），
    GPU 侧只负责等价于 ``active_block`` 的那部分（本文件 738-865 行）。
    """
    mats = materials or load_materials()
    p = mats.params
    lw = max(8, int(round(width / float(LOW_SCALE))))
    lh = max(8, int(round(height / float(LOW_SCALE))))
    rts = _rasterize(groups, (lw, lh), width, height)

    def _any(a) -> bool:
        return a is not None and bool(np.any(a))

    if not (_any(rts.normal) or _any(rts.subtract) or _any(rts.dis_normal)
            or _any(rts.dis_subtract) or _any(rts.ready_normal)
            or _any(rts.ready_subtract) or _any(rts.appear_normal)
            or _any(rts.appear_subtract)):
        return None

    #: 与 :func:`apply_block_field` 保持逐行一致：`preview` 含 ready 窗口块、
    #: appear 块与**失效态块**（disabled_normal/subtract，无权重）。
    _pv_src = [rts.ready_normal, rts.ready_subtract, rts.dis_normal,
               rts.dis_subtract, rts.appear_normal, rts.appear_subtract]
    preview_low = np.maximum.reduce([v for v in _pv_src if v is not None])
    if getattr(rts, "fade_mask", None) is not None:
        preview_low = np.maximum(preview_low, rts.fade_mask)
    if float(preview_low.max(initial=0.0)) <= 1e-4:
        preview_low = None

    # 实测：**当时未生效区没有任何纹理，就是纯色** ⇒ appear 不并入
    # enabled 掩码（默认 0）；未生效区由下面的 `preview_fill` 平涂淡红层负责。
    # 设 `PHI_APPEAR_COMPOSE=0.667`（= 材质 `_FillOpacity`）可回到 §14 的"同一条纹理"。
    _ap_env = os.environ.get("PHI_APPEAR_COMPOSE", "0")
    try:
        _ap = float(_ap_env)
    except (TypeError, ValueError):
        _ap = 0.0
    compose_raw = block_compose_pass0(rts.normal, rts.subtract, mats.displace, t, p)
    compose_low = compose_raw
    if _ap > 0.0:
        _ap_mask = np.zeros_like(compose_low)
        if rts.appear_normal is not None:
            _ap_mask = np.maximum(_ap_mask, rts.appear_normal)
        if rts.appear_subtract is not None:
            _ap_mask = np.maximum(_ap_mask, rts.appear_subtract)
        compose_low = np.clip(compose_raw + np.float32(_ap) * _ap_mask,
                              np.float32(0.0), np.float32(1.0))
    #: pass 0 的结果 CPU/GPU 共用同一个；之前这里对相同参数又算了一遍（热路径 6.3 ms/帧）。
    compose_act = compose_raw
    # ★ 2026-12-06 实机：平涂层**全填满**（不再按 compose 挖掉生效区）。
    _pv_mode = os.environ.get("PHI_PREVIEW_FILL", "1")
    if _pv_mode == "0":
        preview_low = None
    # 白扫光只在 ready 阶段：ready 掩码本身（与平涂层同源，GL 端做 bilinear 采样）
    ready_only_low = np.maximum(rts.ready_normal, rts.ready_subtract)
    #: 真实 disabled 掩码（只给 GL 的 diff_r/cover 用，保持 discard 行为）
    dis_all_n = rts.dis_normal
    dis_all_s = rts.dis_subtract
    if rts.appear_normal is not None:
        dis_all_n = np.maximum(dis_all_n, rts.appear_normal)
    if rts.appear_subtract is not None:
        dis_all_s = np.maximum(dis_all_s, rts.appear_subtract)
    dis_all_n = np.maximum(dis_all_n, rts.ready_normal)
    dis_all_s = np.maximum(dis_all_s, rts.ready_subtract)
    if getattr(rts, "fade_mask", None) is not None:
        dis_all_n = np.maximum(dis_all_n, rts.fade_mask)
        dis_all_s = np.maximum(dis_all_s, rts.fade_mask)
    dis_x_low, _dis_y_low = block_compose_pass1(dis_all_n, dis_all_s)
    effect_low = edge_mask(compose_act, int(p.get("EdgeSize", 1)), effect_scale=2)

    ready_n = dis_all_n
    ready_s = dis_all_s
    has_active = (compose_low.size and float(compose_low.max(initial=0.0)) > 1e-4) \
        or (float(effect_low.max(initial=0.0)) > 1e-4) \
        or (float(np.max(np.abs(ready_s - ready_n) * dis_x_low, initial=0.0)) > 1e-4)
    # exact 取样输入：**仅对拍用**（`PHI_BFGL_EXACT=1` 打开）。默认关——
    # 实测它对最终帧并不更好（残差主要是噪域内部采样整帧 scene 时把 GL/CPU 的
    # 音符光栅化差放大），而每帧多花 ~180 ms。
    # 预告层纹理坐标：默认**屏幕 uv**（与 `apply_block_field` 的 `_pv_uv=None` 同约定）；
    # `PHI_PREVIEW_BLOCK_UV=1` 时才算出块本地 uv 场（A/B 用）。
    _pv_block_uv_gpu = os.environ.get("PHI_PREVIEW_BLOCK_UV", "0") == "1"
    _pv_uv_gpu = None
    if _pv_block_uv_gpu:
        _pv_uv_gpu = _local_uv_fields(
            (lw, lh),
            [q[0] if (isinstance(q, tuple) and len(q) == 2
                      and isinstance(q[1], (int, float))) else q
             for _k in ("disabled_normal", "disabled_subtract", "ready_normal",
                        "ready_subtract", "appear_normal", "appear_subtract",
                        "fade_normal", "fade_subtract")
             for q in (groups.get(_k) or ())],
            float(lw) / float(width), float(lh) / float(height))
    exact = (_gpu_exact_inputs(t, p, mats, width, height, preview_low is not None)
             if os.environ.get("PHI_BFGL_EXACT") == "1" else None)
    return {
        "lw": lw, "lh": lh,
        "compose": np.ascontiguousarray(compose_low, dtype=np.float32),
        "effect": np.ascontiguousarray(effect_low, dtype=np.float32),
        "ready": np.ascontiguousarray(ready_only_low, dtype=np.float32),
        #: diff_r / cover 用真实 disabled 掩码（保持原有 discard 行为；别用常数！）
        "disn": np.ascontiguousarray(ready_n, dtype=np.float32),
        "diss": np.ascontiguousarray(ready_s, dtype=np.float32),
        "preview": (None if preview_low is None
                    else np.ascontiguousarray(preview_low, dtype=np.float32)),
        #: ★ 2026-12-06：默认 None ⇒ GL pass0 用**屏幕 uv**（纹理密度恒定、不随块
        #: 缩放拉伸，见 `apply_block_field` 里 `PHI_PREVIEW_BLOCK_UV` 的说明）。
        #: 只有 A/B 钩子 `PHI_PREVIEW_BLOCK_UV=1` 时才给块本地 uv0 场。
        "preview_uv": (None if (preview_low is None or _pv_uv_gpu is None) else
                       (np.ascontiguousarray(_pv_uv_gpu[0], dtype=np.float32),
                        np.ascontiguousarray(_pv_uv_gpu[1], dtype=np.float32))),
        "has_active": bool(has_active),
        #: appear 区不做流场扭曲：1=生效区（可扭曲），0=appear 区
        #: （与 `apply_block_field` 里的 `_par_mask` 同一约定，见 ISSUE_APPEAR_WARP.md）。
        "parmask": (None if os.environ.get("PHI_APPEAR_PAR", "2") == "1"
                    else (compose_act > np.float32(1e-4)).astype(np.float32)),
        #: HiddenAfter 淡出权重（1/8 屏 0..1）；GL 侧乘在合成 alpha 上。
        "fade": (None if getattr(rts, "fade_weight", None) is None
                 else np.ascontiguousarray(rts.fade_weight, dtype=np.float32)),
        "params": p, "materials": mats, "t": float(t),
        "displace": mats.displace, "spark": mats.spark,
        "exact": exact,
    }


def _mirror_index(u, v, size: int) -> tuple[np.ndarray, np.ndarray]:
    """`_sample(wrap="mirror", nearest=True)` 实际会取到的 texel 索引。"""
    f32 = np.float32
    mu = _mirror_uv(np.asarray(u, dtype=f32))
    mv = _mirror_uv(np.asarray(v, dtype=f32))
    hi = f32(1.0) - f32(1e-6)
    iu = np.floor(np.clip(mu, f32(0.0), hi) * f32(size))
    iv = np.floor(np.clip(f32(1.0) - mv, f32(0.0), hi) * f32(size))
    return iu.astype(np.uint16), iv.astype(np.uint16)


def _repeat_index(u, v, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """`_sample(wrap="repeat", nearest=True)` 实际会取到的 texel 索引（size=(h,w)）。"""
    f32 = np.float32
    hh, ww = int(size[0]), int(size[1])
    # uu 已在 [0,1) → astype(int32) 等价于 floor，比 floor+mod 少两次全屏运算
    uu = np.mod(np.asarray(u, dtype=f32), f32(1.0))
    vv = np.mod(f32(1.0) - np.asarray(v, dtype=f32), f32(1.0))
    iu = (uu * f32(ww)).astype(np.int32)
    iv = (vv * f32(hh)).astype(np.int32)
    np.clip(iu, 0, ww - 1, out=iu)
    np.clip(iv, 0, hh - 1, out=iv)
    return iu.astype(np.uint16), iv.astype(np.uint16)


def _cell_to_full(par_cu, par_cv, cell, width, height):
    """把细胞分辨率（6px 格）的 par 展开到全分辨率（最近邻，用 repeat 更快）。"""
    n = int(cell)
    out = []
    for arr in (par_cu, par_cv):
        big = np.repeat(np.repeat(arr, n, axis=0), n, axis=1)
        out.append(np.ascontiguousarray(big[:height, :width]))
    return out[0], out[1]


def _gpu_exact_inputs(t: float, p: dict, mats, width: int, height: int,
                      need_preview: bool) -> dict | None:
    """把 GPU 端所有贴图取样坐标在 CPU 用 float64 定死（GPU 只 texelFetch）。

    GPU 全程 float32、CPU 的 `_sample()` 是"float64 算坐标 → 降 float32 → floor"，
    两边在 texel 边界上会取到不同 texel（实测 1~3% 像素差 1 格、最深 200+ 灰阶）。

    分辨率选择：
    * **位移贴图的两个 tap / par**：格子是 `_snap(uv*_DisplaceMap_ST)` 的马赛克格，
      屏幕空间尺寸 = `6/stx × 6/sty`（本工程 7.5×20 px）→ 只在这些格上算一次。
    * **scene / spark**：坐标逐像素变化（scene = 6px 马赛克 + 格常数 par），
      全分辨率算（uint16 / uint8 索引，上传很便宜）。
    """
    if mats.displace is None and mats.spark is None:
        return None
    cell = float(p.get("BackgroundPixelScale", 6.0)) or 6.0
    speed = float(p.get("DisplaceSpeed", 1.5))
    dxn, dyn = _normalize2(p.get("DisplaceDirection", (1.0, 1.0)))
    stx, sty = DISPLACE_ST
    ext = float(p.get("SparkDisplaceIntensity", 2.39))
    dsz = int(mats.displace.shape[0]) if mats.displace is not None else 1
    ssz = (int(mats.spark.shape[0]), int(mats.spark.shape[1])) \
        if mats.spark is not None else (1, 1)
    a = t * TIME_X_SCALE * speed

    # ---- tap / par：马赛克格分辨率（格宽 6/stx, 格高 6/sty 像素）----
    tw = max(1, int(np.ceil(width * stx / cell)))
    th = max(1, int(np.ceil(height * sty / cell)))
    # 取每个马赛克格的**代数中心**对应的屏幕像素中心 uv
    rep_x = ((np.arange(tw, dtype=np.float64) * cell + cell * 0.5) / stx - 0.5) / width
    rep_y = (1.0 - ((np.arange(th, dtype=np.float64) * cell + cell * 0.5) / sty - 0.5)
             / height)
    cux = np.repeat(np.asarray(rep_x, np.float32)[None, :], th, axis=0).reshape(-1)
    cuy = np.repeat(np.asarray(rep_y, np.float32)[:, None], tw, axis=1).reshape(-1)
    ta_u, ta_v = _snap(cux * stx + dxn * a, cuy * sty + dyn * a, width, height, cell)
    tb_u, tb_v = _snap(cux * stx + (-dyn) * a, cuy * sty + dxn * a, width, height, cell)
    ia_u, ia_v = _mirror_index(ta_u, ta_v, dsz)
    ib_u, ib_v = _mirror_index(tb_u, tb_v, dsz)
    tap_idx = np.ascontiguousarray(
        np.stack([ia_u, ia_v, ib_u, ib_v], axis=-1).astype(np.uint8).reshape(th, tw, 4))
    # par / disp：用 CPU 的 `_displace_field`（同一组 tap）
    disp_c, (par_cu, par_cv), _ = _displace_field(t, p, cux, cuy, width, height,
                                                  mats.displace)
    disp_c = np.ascontiguousarray(np.asarray(disp_c, np.float32).reshape(th, tw))
    par_cu = np.asarray(par_cu, np.float32).reshape(th, tw)
    par_cv = np.asarray(par_cv, np.float32).reshape(th, tw)

    # ---- 把 par / disp 展开到全分辨率（按马赛克格索引）----
    cx = np.minimum(np.floor((np.arange(width, dtype=np.float64) + 0.5) * stx / cell)
                    .astype(np.int64), tw - 1)
    cy = np.minimum(np.floor((np.arange(height, dtype=np.float64) + 0.5) * sty / cell)
                    .astype(np.int64), th - 1)
    par_u_full = np.ascontiguousarray(par_cu[cy][:, cx])
    par_v_full = np.ascontiguousarray(par_cv[cy][:, cx])
    disp_full = np.ascontiguousarray(disp_c[cy][:, cx])

    uvx, uvy = _uv_grid(width, height)
    # ---- scene（6px 马赛克 + 格常数 par，repeat，1/3 网格）----
    sw, sh = max(4, int(round(width / 3.0))), max(4, int(round(height / 3.0)))
    snap_u, snap_v = _snap(uvx, uvy, width, height, cell)
    sc_u, sc_v = _repeat_index(snap_u + par_u_full, snap_v + par_v_full, (sh, sw))
    scene_idx = np.ascontiguousarray(np.stack([sc_u, sc_v], axis=-1))
    # ---- spark（逐像素，repeat）----
    sk_u, sk_v = _repeat_index(uvx * SPARK_ST[0] + par_u_full * ext,
                               uvy * SPARK_ST[1] + par_v_full * ext, ssz)
    spark_idx = np.ascontiguousarray(np.stack([sk_u, sk_v], axis=-1).astype(np.uint8))

    preview = None
    if need_preview:
        ap = t * TIME_X_SCALE * float(p.get("DisabledDisplaceSpeed", 0.30))
        pa_u, pa_v = _mirror_index(uvx * stx + dxn * ap, uvy * sty + dyn * ap, dsz)
        pb_u, pb_v = _mirror_index(uvx * stx + (-dyn) * ap, uvy * sty + dxn * ap, dsz)
        psu, psv = _repeat_index(uvx * SPARK_ST[0], uvy * SPARK_ST[1], ssz)
        preview = {
            "tap": np.ascontiguousarray(
                np.stack([pa_u, pa_v, pb_u, pb_v], axis=-1).astype(np.uint8)),
            "spark": np.ascontiguousarray(
                np.stack([psu, psv], axis=-1).astype(np.uint8)),
        }
    return {
        "disp_avg": disp_full,
        "tap_idx": tap_idx, "tap_cell": cell, "tw": tw, "th": th,
        "scene_idx": scene_idx, "scene_grid": (sw, sh),
        "spark_idx": spark_idx, "spark_size": ssz,
        "preview": preview,
    }


__all__ = [
    "DEFAULT_PARAMS", "BlockFieldMaterials", "load_materials",
    "apply_block_field", "apply_block_field_scene",
    "apply_block_field_legacy", "block_compose_pass0", "block_compose_pass1",
    "edge_mask", "active_block", "rgb2hsv", "_hsv2rgb_hue",
]