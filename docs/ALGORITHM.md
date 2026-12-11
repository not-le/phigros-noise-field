# 算法：噪域（`BlockArea`）渲染链路

本文说明 `noisefield/` 里每个函数对应官方的哪一步。所有常量都来自游戏本体的反汇编与
shader 原文（见 [PROVENANCE.md](PROVENANCE.md)），没有"调参凑观感"的成分。

## 1. 数据：`blockAreaList`

谱面 JSON 顶层字段 `blockAreaList`，每个块的字段：

| 字段 | 语义 |
|---|---|
| `topRightPercentage` / `bottomLeftPercentage` | 屏幕百分比（x 向右、y **向上**，0..1 可见；超出即出屏） |
| `appearTime` / `enableTime` / `disableTime` / `disappearTime` | 四个阶段边界（秒，谱面时间） |
| `isSubtract` | 减法块：把普通块的遮罩挖掉 |
| `moveEvents` | `[{time, endPosition:{x,y}, easeTypeX/Y}]`，`endPosition` 是**缩放前**的块中心 |
| `scaleEvents` | `[{time, scale:{x,y}, anchor:{x,y}, easeTypeX/Y}]`，`scale` 是倍率 |
| `rotateEvents` | `[{time, rotation, anchor:{x,y}, easeType}]`，单位度 |

阶段状态机（`area.block_state`）：

```
t < appearTime                  → None        （完全不画）
appearTime ≤ t < enableTime     → "appear"    （ReadyBlock：只出现在 disabled RT）
enableTime ≤ t < disableTime    → "enable"    （正常块几何）
disableTime ≤ t < disappearTime → "disable"   （disabled RT 的"残影"）
t ≥ disappearTime               → None
```

缓动：0 = 线性，1..12 = Sine/Quad/Cubic/Quart 的 In/Out/InOut，13 = 保持，14 = 瞬跳，15 =
`animationCurve` 关键帧（本实现按折线处理）。未知值按线性兜底。

坐标换算（`area.block_screen_rect`）：官方 `GetBlockGeometry` 先把百分比投到
`P' = (P - 0.5) * (10*aspect, 10)` 的世界坐标，再按固定高度投影，等价于
`px = P.x * W`、`py = (1 - P.y) * H`。缩放围绕 `anchor`、旋转围绕 `anchor`，
两者都在"屏幕百分比"空间里做，所以同一份几何在不同分辨率下形状一致。

## 2. 四个低分辨率 RT（`1/8` 屏幕）

`BlockRender.Start` 用 `CreateRenderTexture(Screen.width >> 3, Screen.height >> 3, …)`
建了一批 RT（`LOW_SCALE = 8`）：

| RT | 尺寸 / 通道 | 写入者 | 读取者 |
|---|---|---|---|
| `normalBlockRT` | `w/8, h/8` R | enable 普通块几何 | BlockCompose pass 0 |
| `subtractBlockRT` | `w/8, h/8` R | enable 减法块几何 | BlockCompose pass 0 |
| `disabledNormalBlockRT` | `w/8, h/8` XY | disable/appear 普通块 | BlockCompose pass 1 |
| `disabledSubtractBlockRT` | `w/8, h/8` XY | disable/appear 减法块 | BlockCompose pass 1 |
| `…NormalReadyBlockRT` / `…SubtractReadyBlockRT` | `w/8, h/8` XY | **appear** 块（ReadyBlock 材质） | ActiveBlock |
| `composedEnabledBlockRT` | `w/8, h/8` R | BlockCompose pass 0 | ActiveBlock `_ComposeRT` |
| `composedDisabledBlockRT` | `w/8, h/8` XY | BlockCompose pass 1 | ActiveBlock `_ReadyComposeRT` |
| `effectRT` | `2w, 2h` R | EdgeMask（膨胀 − compose） | ActiveBlock `_EffectRT` |
| `sceneColorRT` | `w/6, h/6` RGB | 整帧 1/6 拷贝 | ActiveBlock `_SceneColor` |
| `touchBlockRT` | `w/8, h/8` R | touch 相机 | ActiveBlock `_TouchHoverRT` |

> `2w, 2h` 是**两倍**屏幕：EdgeMask 在更高分辨率上做膨胀，避免低分辨率掩膜的锯齿。

## 3. `BlockCompose` 两个 Pass（`field.block_compose_pass0/1`）

* **pass 0**（enable）：`R = normal，A = 1 - subtract` —— 减法块在地面上的"洞"。
  颜色最后乘 `_ComposeColor`，并按 `_ClampThresholdLow/High` 做阈值化
  （`_ClampThresholdHigh = 0.12`，见 `materials.json`）。
* **pass 1**（disabled/appear）：普通块与减法块各自一张 XY 图，做
  `X - Y` 组合出"残影"遮罩，再用 `_ReadyColor` 上色。

两趟都是**一位/两位**的低分辨率 R（或 XY）遮罩，没有 RGB。

## 4. `EdgeMask`（`field.edge_mask`）

`effectRT = dilate9(compose) - compose`：9 邻域最大值膨胀减去自身，得到块边缘一圈。
采样用 `Block` 贴图（32²，R8，Point + Clamp）做噪声调制，所以边缘是"被撕碎"的，
不是干净的几何轮廓。

## 5. `ActiveBlock` 全屏合成（`field.active_block`）

一次全屏 Pass，输入是上面所有 RT + `sceneColorRT` + 三张噪波贴图，输出 RGBA：

1. **compose 层**：`composedEnabledBlockRT` 决定"实心区"的 alpha 与颜色
   （`_ComposeColor`，默认偏红）。
2. **disabled 层**：`composedDisabledBlockRT` 的 XY 决定残影强度（`_ReadyColor`）。
3. **effect 层（描边/撕边）**：`effectRT` × `BlockNoise1` 采样 → 增加 alpha，
   并把颜色往 `_EffectColor` 推。
4. **颗粒（`sceneColorRT`）**：把整帧降到 1/6 分辨率再取，作为"背景色采样"喂给
   spark 层的 HSV 色相/饱和；它**不会**把背景贴回去，也不擦除音符
   （旧实现把 `_SceneColor` 当成"位移后的背景"是错的）。
5. **白点/闪光（`PointNoise`）**：阈值 + 时间抖动，产生零星亮点。
6. **位移**：`compose` 的 UV 按 `_DisplaceMap`（`BlockNoise1`）位移，
   速度用 `_Time.x = t/20`（Unity 的 `_Time = (t/20, t, 2t, 3t)`），
   所以位移场走得比白扫光慢 20 倍。
7. **混合**：`Blend SrcAlpha OneMinusSrcAlpha` → `out = dst*(1-alpha) + rgb*alpha`。

内部坐标一律用 **GLSL uv**：`u = (x+0.5)/W`、`v = 1 - (y+0.5)/H`（v 向上），
这样每条公式都能和 shader 行号一一对应；只在采样时换算成 numpy 的行号。

## 6. 采样器约定（`field._sample` / `_mirror_uv`）

| 贴图 | 尺寸 | Filter | Wrap |
|---|---|---|---|
| `BlockNoise1` | 256² R8 | Point | Mirror |
| `PointNoise` | 128² R8 | Point | Repeat |
| `FD_Noise_00000` | 256² | Point | Mirror |
| `Block` | 32² R8 | Point | Clamp |

RT 里只有 `effectRT` 是 Bilinear，其余全部 Point（`CreateRenderTexture` 的第 5 参
= FilterMode，默认 0）。`Mirror` 的周期是 2（`mod(x, 2)` 再镜像），和 GPU 的
`TextureWrapMode.Mirror` 一致。

## 7. 缓存与确定性

* 块纹理（填充 + `BlockNoise1` 颗粒 + 官方描边）按 `(state, w, h, 时间桶)` 缓存，
  时间桶 50 ms —— 同一桶内纹理逐位一致，既保证确定性又提高命中率。
* 索引网格、仿射变换矩阵、噪波源图各自有 LRU 缓存，预算按像素数计。
* 因为所有中间量都是 float32 且运算顺序固定，同一输入重复渲染**逐字节一致**。

## 8. 与 GPU 路径的关系

`field_gpu.py` 用同一套公式生成 GLSL（uniform 名与官方一致），并提供 numpy 参考实现
用于对拍。`gpu_inputs(t, groups, w, h)` 返回 `(uniform 字典, 贴图数组)`，可以自己接
OpenGL / Vulkan / WebGL。CPU 路径与 GPU 路径的目标是"同输入同输出"，
现有对拍误差主要来自半浮点 RT（官方 `R16G16B16A16_SFloat`）。