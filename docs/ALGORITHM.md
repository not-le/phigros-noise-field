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

## 1.5 覆盖判定：哪些像素会被处理

**完全不看画面内容**——不是图像识别，是谱面几何的遮罩。判定链（每帧、逐像素）：

1. **块四边形**：`topRightPercentage` / `bottomLeftPercentage` 加该时刻的
   move/scale/rotate 事件 → 屏幕四边形（百分比 × 分辨率）。
2. **相位**（`block_state`）：
   | 时间段 | 进哪条通路 | 可见效果 |
   |---|---|---|
   | `appearTime`–`enableTime` | ready RT | 未生效：无实心红场，只有很淡的分层 |
   | `enableTime`–`disableTime` | normal / subtract RT | 实心红场 + 颗粒 + spark |
   | `disableTime`–`disappearTime` | disabled RT | 淡红残影（有 fade 权重） |
   | 其它 | 不画 | 一个像素都不动 |
3. **compose 掩码**（在 **1/8 屏分辨率**上算，因为官方 RT 是 `Screen/8`）：
   `pass0 = |subtract − normal|`（对称差 → `isSubtract` 块在这里把普通块挖成洞），
   再过阈值（`_ClampThresholdLow/High`）。边界因此带 ~8 px 台阶。
4. **边缘带**：`effect = dilate9(compose)@2×1/8 − compose` —— 只覆盖"边界一圈"，
   给描边/撕边用；内部是填充 + 颗粒，两者强度分别由 `_FillOpacity` / `_EdgeOpacity` 决定。
5. **16:9 裁边**：官方 shader 自带 `discard`：`|x − W/2| > 0.8889·H` 的像素直接丢弃，
   所以超宽屏（20:9 手机）左右两侧不会有噪域。
6. **最终 alpha**：
   `alpha = clamp((compose·_FillOpacity + effect·_EdgeOpacity) · has_fill · keep)`；
   `alpha = 0` 的像素输出**逐字节等于原帧**。
7. **边界不是几何直边**：compose 的采样 UV 被位移场推过
   （`uv = p + par·_DisplaceStrength`，`par` 来自 `BlockNoise1` 双 tap），所以可见边界是
   抖动/撕裂的。实测：单个 25% 面积的块 → 实际改动 **26.3–27.6%** 的像素，
   边界外扩 30–60 px @1080p（位移场 + 边缘带，不是误差）。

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

## 5.5 扭曲（位移场）到底作用在哪几处采样

位移场 `par` 由 ``_displace_field()`` 算出：用 `BlockNoise1` 双 tap
（`dir·A` 与 `0.83·(-dir.y, dir.x)·A`，`A = _Time.x·_DisplaceSpeed`，`_Time.x = t/20`）
取两个值相减得到二维位移向量，再乘各自的 strength。它**只改层内部的采样坐标**，
一共三处（外加 disabled 层一处）：

| # | 位置 | 被位移的东西 | 参数（materials.json 真值） |
|---|---|---|---|
| 1 | `block_compose_pass0` | **compose 掩码**的采样 uv → 实心区/洞的边界被撕开 | `_DisplaceSpeed 2.59`、`_DisplaceStrength 0.10` |
| 2 | `active_block` 的 scene 采样 | 取色用的 1/8 马赛克副本 → 红区里"流动的像素画" | `_DisplaceSpeed 1.5`、`_DisplaceStrength 0.15` |
| 3 | `active_block` 的 spark 采样 | 白点/星屑的位置 | `_SparkDisplaceIntensity 2.39` |
| 4 | `preview_fill`（appear/disable 的淡红层） | 淡红层内部的颗粒采样 | 同 2 |

**写回是逐像素同坐标的**，这是它不可能"搬动画面"的根本原因：

```
out[y, x] = rgb[y, x] * 255 + frame[y, x] * (1 - alpha[y, x])     # prepul / premul 混合
```

等式两边是同一个 `(y, x)`——输出像素只吃**它自己**那个位置的帧像素，没有任何
`frame[y + dy, x + dx]` 参与，也没有把某个像素的值写到别的坐标。位移改变的是
"从哪读掩码/贴图/取色副本"，读出来的结果是**权重或颜色**，不是"被搬到别处的图像"。

关键：**位移加在"读"上，不加在"写"上**。

* 写回永远是同坐标：`out[y,x] = rgb[y,x]*255 + frame[y,x]*(1-alpha[y,x])`；
* 但 #2 那一路（`_SceneColor` 取色副本）读到的是**位移后、6 px 马赛克化**的画面，
  它决定了红区里**看得见的画面内容**——所以**红区内的画面是会被扭曲的**
  （1920×1080 实测：横向最大 ≈130 px、纵向最大 ≈90 px，中位 ≈25 px）；
* 红区外 `alpha = 0` → 输出逐字节等于原帧，画面完全不动；
* 所以"哪些部分被扭曲"= 掩码覆盖到的那部分像素（由 `blockAreaList` 决定），
  与画面上是曲绘、音符还是 UI 无关——不需要"哪里是音符"的信息。

想让**曲绘本身几何变形**（整屏波涌/液化的效果），噪域不提供；那是关卡后处理链
（Glitch / GlitchDog / RGBShift 等）的活。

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

## 8. GPU 路径

GPU 版把「全屏合成」这一段（上面第 5 节的 1–7 步）搬进一个全屏片元着色器，其余留在 CPU：

```
CPU                                   GPU（1 个全屏三角形，fragment = Unlit/ActiveBlock）
block_groups()   块几何 + 事件采样      u_mask      compose / preview 掩码
_rasterize       1/8 屏 6 张掩码 RT     u_effect    EdgeMask（2×1/8 屏，已膨胀）
block_compose_*  两 Pass               u_ready / u_disn / u_diss
edge_mask        9 邻域膨胀             u_scene     当前帧（内部 glCopyTexSubImage2D）
gpu_inputs()     打成 uniform/纹理包    u_displace / u_spark / u_noise
                                        → Blend SrcAlpha OneMinusSrcAlpha
```

对应实现：

| 文件 | 内容 |
|---|---|
| `noisefield/gpu.py` | `GPURenderer`：帧缓冲、上传掩码、`glReadPixels` 读回 |
| `noisefield/field_gl.py` | `GLBlockField`：`Unlit/ActiveBlock` 的 GLSL 实现（含 disable/preview Pass） |
| `noisefield/glctx.py` | 离屏上下文（Windows/WGL，纯 ctypes，不用 glfw/moderngl） |
| `noisefield/field_gpu.py` | 掩码链的 GLSL 版（`GLBlockMasks`，可选；亚像素与 CPU 差 1 texel） |

两个约定要注意：

* **行序**：CPU 的掩码数组第 0 行是画面顶部，GLSL 里 uv 的 `v=0` 是画面底部，所以上传前
  要把 1/8 屏数组 `flipud` 一次（`gpu.py::_flip_low_res`）；帧本身也是「上传前翻、读回后翻」。
* **`_Time.x`**：位移场用 `t/20`（Unity 的 `_Time`），白扫光/spark 用 `t`，和 CPU 一致。

CPU 与 GPU 的输出结构、亮度、颜色一致，但颗粒/马赛克的取样点位不同（CPU 用
numpy/cv2 `remap`，GPU 用 `texelFetch`，放大到全屏后不是逐像素对齐），1080p 平均差约
13/255。要逐像素一致请用 CPU 路径；要帧率请用 GPU 路径（1080p 常见规模 70–100 fps）。
