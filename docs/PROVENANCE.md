# 这些常量是怎么来的（方法与证据）

本仓库的实现原则：**只做逆向，不做拟合**。下面每一项都能回到游戏本体的某个地址或某份
shader 原文；不靠"看着像"来调参数。

## 1. 目标与工具链

* 目标：**Phigros 4.1.0.1（Android，arm64-v8a）** 的安装包。
* 代码侧：`Il2CppDumper` 导出 `dump.cs`（类/字段/方法签名）与 `global-metadata.dat`；
  再用 `radare2` / `objdump` 直接反汇编 `libil2cpp.so` 里对应 RVA 的函数体。
* 资源侧：从 `assets/aa/Android/*.bundle` 里用 UnityPy 读 `Material` 的
  `m_SavedProperties`（float / color / texenv）、`Shader` 的 `m_ParsedForm`（Pass 状态、
  `Blend`、`Cull`、`ZWrite`）、`Texture2D` 的像素与 `TextureSettings`（FilterMode / WrapMode）。
* 场景侧：`BlockRender` 相关的 `CreateRenderTexture` 调用参数（尺寸、格式、filter）。

## 2. 代码侧关键地址（arm64，`libil2cpp.so` 内 RVA）

| RVA | 符号 / 作用 |
|---|---|
| `0x1D70850`–`0x1D708C4` | `BlockRender.Start` 里第一批 `CreateRenderTexture`：`sceneColorRT = Screen × 1/6`（魔数 `0x2AAAAAAB / 2³²`） |
| `0x1D7091C` | `CreateRenderTexture` 的宽高 `asr #3` ⇒ 各块 RT 为 `w/8, h/8` |
| `0x1D7092C` | 同上，第二组 RT |
| `0x1D70A2C` / `0x1D70A44` | RT 格式（`RenderTextureFormat`）写入 |
| `0x1D70A78` / `0x1D70A88` / `0x1D70A98` | `normalBlockCamera`、`subtractBlockCamera` 的 targetTexture 赋值 |
| `0x1D70AC0` / `0x1D70AD4` / `0x1D70AE8` / `0x1D70AFC` | `disabledNormal/Subtract` 与 `…Ready` 四台相机的 targetTexture |
| `0x1D70BC0`–`0x1D70C80` | `ActiveBlock` 材质的 7 次 `SetTexture`（属性 ID `0x08/0x0C/0x10/0x14/0x18/0x20/0x3C`） |
| `0x1D7156C` / `0x1D718C4` / `0x1D719C4` / `0x1D719EC` / `0x1D71A00` | `LateUpdate`：`Blit(blockCompose, pass 0/1)` → `RenderEffects` |
| `0x1D71B9C` | `RefreshSceneColorCommands`（整帧 → `sceneColorRT` → `ActiveBlock` 全屏 Blit） |
| `0x1D71C40` / `0x1D71C54` / `0x1D71CB8` / `0x1D725CC` | RT 释放与 `RenderTexture.Release` |
| `0x1CDE4B8` | `GetBlockGeometry`：百分比 → 世界坐标 → 尺寸/中心 |
| `0x1CDF338` | `UpdateBlockInfo`：`moveEvents` / `scaleEvents` / `rotateEvents` 的插值语义 |

> RVA 与游戏版本强相关。换版本后这些地址会变，但**算法**不变；本仓库的公式按"行为"
> 组织，版本升级只需重做一遍取证。

## 3. 资源侧：`assets/block/materials.json`

从 APK 里两份材质读出（`ActiveBlock`、`BlockCompose`，另有 `DisabledBlock` / `ReadyBlock` /
`SubtractBlockBlender` / `EdgeMask` / `BlockSprite` 作交叉校验）：

* `floats`：`_ComposeColor`、`_EffectColor`、`_ReadyColor`、`_ClampThresholdLow/High`、
  `_BackgroundPixelScale`、`_DisplaceSpeed/Strength/Direction`、`_TouchHoverStrength` 等
  uniform 的真值；
* `colors`：同上按 `Color` 存的项；
* `textures`：`_MainTex` 的 `scale/offset`（`_ST`），决定颗粒/描边的平铺；
* `pptr`：`_NoiseMap`、`_SparkMap`、`_DisplaceMap`、`_TouchDisplaceMap` 指向哪张贴图。

交叉校验：`pptr` 与 `pptr_cross_check` 两份独立解析结果一致，材质里引用的贴图名与
`texture_name_convention` 也对得上，说明没有串位。

## 4. 贴图（`assets/block/*.npy`）

`Material` 引用的四张贴图直接从 APK 的 `Texture2D` 解出，按原始通道存成 0..1 的
`float32`（`*_raw.npy`）：

| 贴图 | 尺寸/通道 | Filter | Wrap |
|---|---|---|---|
| `BlockNoise1` | 256² R8 | Point | Mirror |
| `PointNoise` | 128² R8 | Point | Repeat |
| `FD_Noise_00000` | 256² | Point | Mirror |
| `Block` | 32² R8 | Point | Clamp |

Filter / Wrap 来自 `Texture2D.m_TextureSettings`，不是猜的；这些值直接决定颗粒的形状
（Point 采样让噪声是硬颗粒而不是糊的）。

## 5. Shader 原文

`Shader` 资产的 `m_ParsedForm` 给出每个 Pass 的完整 GLSL（Unity 导出的 HLSL→GLSL 结果），
公式逐行抄进 numpy：

* `Unlit/BlockCompose`（两 Pass）：`R = normal`、`A = 1 - subtract` 的阈值化。
* `Unlit/ActiveBlock`：compose / disabled / effect / spark / sceneColor HSV 的合成与
  `Blend SrcAlpha OneMinusSrcAlpha`。
* `Unlit/EdgeMask`：9 邻域膨胀 − 自身，`Block` 贴图调制。

代码注释里的 `[F:194]`、`[F:236-283]` 这类标记就是 GLSL 文件里的行号，便于复核。

## 6. 怎么验证的

1. **逐像素对比**：同一帧（同谱面时间、同分辨率）与真机录屏对帧，统计差值分布；
   阈值取"人眼不可见"的 ≤1/255 为主，主要残差来自半浮点 RT。
2. **A/B 单变量**：每次只改一个常量的两种取值（例如 `sceneColorRT` 降采样 1/3 还是 1/6），
   出图对比，避免"一次改一堆"说不清因果。
3. **纯函数回归**：`tests/test_smoke.py` 里断言"同输入逐字节一致"，防止缓存/浮点顺序
   带来的不确定行为。

## 7. 本仓库**没有**包含

* 渲染器主干（音符、判定线、HUD、后处理链等）—— 噪域只吃"已经渲染好的 RGB 帧"。
* 任何游戏资源包、谱面文件、录屏。
* 触摸交互的完整实现（`touchBlockRT` 只保留数据通路）。

## 8. 版权

游戏内部数值、材质参数与贴图版权归 **Pigeon Games / Phigros 开发组**。本仓库把它们
放在一起只为**互操作与逆向研究**（让第三方渲染器能复现官方观感）。若版权方要求，
删除 `assets/block/` 即退回程序化噪声，代码仍然完整可跑。