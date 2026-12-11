# 接入指南（换成自己的渲染器骨架）

本包只负责**噪域这一层**：吃一帧已经渲染好的画面，把噪域叠上去，还你同一尺寸的一帧。
下面写清楚它要什么、放在管线哪一步、以及"能不能和你现有渲染逐像素一致"。

## 1. 输入契约

```python
apply_frame(frame, blocks, t)              # CPU
GPURenderer(w, h).render(frame, t, blocks=blocks)   # GPU
```

| 输入 | 类型 | 说明 |
|---|---|---|
| `frame` | `(H, W, 3) uint8`（RGB，行 0 = 画面顶） | **已经渲染好的整帧**：背景/曲绘、音符、判定线、HUD 都在里面 |
| `blocks` | `list[dict]` | 谱面 JSON 顶层的 `blockAreaList`，**原样传**，不用预处理 |
| `t` | `float` | **谱面时间（秒）**；有 `offset` 的谱面请用 `Chart(blocks, offset=...)` 或自己先加好 |
| `assets/block/` | 随包 | 4 张贴图 + `materials.json`（材质 uniform 真值）；可用 `NOISEFIELD_ASSETS` 换目录 |

只读 `blockAreaList` 里这些字段（其它字段无所谓）：

```
topRightPercentage, bottomLeftPercentage,
appearTime, enableTime, disableTime, disappearTime, isSubtract,
moveEvents[].{time, endPosition{x,y}, easeTypeX/Y, easeType},
scaleEvents[].{time, scale{x,y}, anchor{x,y}, easeTypeX/Y},
rotateEvents[].{time, rotation, anchor{x,y}, easeType}
```

**不需要**：音符、BPM、判定线、曲绘、音频、谱面 offset 之外的任何东西。也不改你的 `frame`（返回新数组）。

## 2. 放在管线的哪一步

官方是 `BlockRender.RefreshSceneColorCommands` 在 `CameraEvent.AfterEverything`（0x12）里
把 `ActiveBlock` 材质 Blit 到 CameraTarget，所以顺序是：

```
你的渲染:  背景/曲绘 → 音符 → 判定线 → HUD → 整帧后处理(Glitch/Bloom/Vignette…) 
           → **噪域**  ← 放这里
           → （如果有超采样）降采样 → 输出
```

两点必须注意：

* **在超采样之后、降采样之前合成**：噪域里的颗粒/马赛克尺度跟分辨率绑定。如果主干按 2× 渲染
  再降采样，而你在 1× 帧上叠噪域，颗粒相位会不同（实测：720p 输出、主干内部 1440p 合成 vs
  在 720p 上叠，平均差 5.4/255）。要么两边都在最终分辨率上合成，要么两边都在 2× 上合成。
* **它会盖住 HUD**（游戏里就是这样，噪域在 HUD 之上）。如果你不想盖 HUD，就得把它放在
  HUD 之前——但那样和游戏不一致。

## 3. 能和你现有渲染逐像素一致吗 —— 能

实测（同一张官方谱面、同一时刻、`--ss 1`、CPU 后端）：

```
主干渲染 --noise-field off 的帧   →   本包 apply_frame(frame, blocks, t)
                                  vs  主干渲染 --noise-field on 的帧
结果：逐字节相同（mean 0.000000, max 0）
噪域自身幅度：mean 40.82/255
```

同一输入帧上，主干的 `engine.block_area` 与本包的 `noisefield` 输出也**逐字节相同**
（本包就是那份代码的副本，只改了资源路径/导入/注释；主干文件一行没动）。

所以"接入就一致"的三个前提是：**同样的分辨率合成、同样的管线位置、同样的 `t`**。

### 如果对不齐，先查这三件事

| 现象 | 原因 |
|---|---|
| 结构对、颗粒/马赛克不同，平均差几个色阶 | 分辨率/超采样位置不同（最常见） |
| 整块位置偏移 | `t` 没加谱面 offset，或者帧时间是"歌曲时间"，本包要"谱面时间" |
| 噪域盖住了不该盖的东西（或没盖住 HUD） | 管线位置不同（应放在 HUD 之后） |

## 4. 曲绘会被噪域扭曲吗 —— 不会（几何不动，颜色会被取样）

噪域对底帧只做两件事，都不搬移像素：

1. **覆盖**：`out = dst*(1-alpha) + src*alpha`。`dst`（你的画面）只以 `1-alpha` 参与，
   **从不被重采样写回**；`compose` 掩码为 0 的像素 `alpha = 0`，逐字节不变。
2. **取色**：底帧会先按 6 px 马赛克取一份 1/8 副本（`_SceneColor` / `sceneColorRT`），
   这份副本进入两处——
   * `s2 = clamp(2*scene - 1)` 作为**填充色的对比拉伸项**：
     `col = fill + (s2 - fill) * _FillStrength`，所以红区里的"像素画"其实是底图的颜色；
   * spark（白点/星屑）层的 HSV 色相/饱和。

   注意这份副本的采样坐标**是被位移场推过的**（`show_uv + par`），所以透过红区看到的
   颜色图案会跟着流场"流动"——**看起来像扭曲，实质是取色**，底图像素的位置没有被改。

实测证据：普通块铺满屏 + `isSubtract` 在中间挖洞，洞里透出的原帧与原图**逐字节相同**
（diff 的 p50 = p95 = 0，差异只出现在洞边缘的撕边/描边）。

> 想区分"取色用的帧"和"被叠加的帧"（例如官方在某一阶段取的 `_SceneColor` 早于 HUD），
> 用 `field.apply_block_field_scene(frame, t, groups, scene_frame=...)`：`frame` 是被叠加的
> 目标，`scene_frame` 只用来取色。

游戏里看到的"画面整体扭动/撕裂"来自关卡后处理链（Glitch / GlitchDog / RGBShift 等），
不是噪域；噪域自己的扭曲只发生在**掩码和颗粒**上（红区形状被流场推动、边缘被撕开）。

### 掩码里没有音符/图层信息，也不需要

掩码（compose / effect / 最终 alpha）是**纯几何**的：只由 `blockAreaList`、时间 `t`、
分辨率、材质参数算出来，**连画面都不读**。可以直接验证——`field._rasterize` →
`block_compose_pass0` → `edge_mask` 这一串没有 frame 参数，算出来的 alpha 覆盖 24.9%
（单个占屏 25% 的块）。

它**不区分**曲绘 / 音符 / UI：

* 区域**内**的像素一律处理（按 `alpha` 叠加 + 取色），不管下面画的是什么；
* 区域**外**的像素一律不动（`alpha = 0`，逐字节等于原帧）。

实测：同一个块、三种完全不同的画面 → 被改动区域（全黑 vs 棋盘）**IoU = 1.0000**；
套在"全白"上只有 7.9% 的像素"看起来变了"，因为白底和混合结果恰好接近——掩码是一样的，
只是颜色巧合让差值看不出来。

所以"曲绘不该被处理"这个前提在游戏语义里不成立：红区盖到哪，曲绘就被盖到哪；
曲绘唯一没被施加的是**几何变形**（位移只改层的采样坐标，不改画面）。

### 为什么不需要音符/图层数据

官方这一步就是**屏幕空间的一次 Blit**：`cmd.Blit(CameraTarget → sceneColorRT)` 取一份副本，
再用 `ActiveBlock` 材质 `Blit(null → CameraTarget)` 盖回去，`Blend SrcAlpha OneMinusSrcAlpha`。
它的输入只有"当前帧的颜色"和 `blockAreaList`，不知道下面画了什么——所以也不需要音符数据。
"噪域在音符/ HUD 上面还是下面"是**管线位置**问题（在哪一步做这次 Blit），不是数据问题。

## 5. 性能与路径选择

| 场景 | 用哪条 | 1080p |
|---|---|---|
| 实时预览/出片 | `GPURenderer` | 10–15 ms/帧（常见规模） |
| 逐像素对拍/回归 | `make_renderer`（CPU） | 0.08–1.3 s/帧 |
| 没有 GPU / 非 Windows | CPU 路径；GPU 需自带 EGL/glfw 上下文 | — |

细节见 [PERFORMANCE.md](PERFORMANCE.md)。