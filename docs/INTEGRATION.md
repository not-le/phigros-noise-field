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

## 4. 曲绘会被噪域扭曲吗 —— **红区内会，红区外不会**

先纠正一个容易说错的点：噪域**确实会扭曲画面**，但只在红区（掩码）以内。

| 位置 | 画面会怎样 |
|---|---|
| 红区**外**（`alpha = 0`） | 逐字节不变 |
| 红区**内** | 画面被**位移 + 6 px 马赛克化**后作为红区的底子显示出来（见下） |
| subtract 挖的洞 | `alpha = 0` → 逐字节不变（实测 p50 = p95 = 0） |

机制：官方 shader 把整帧取一份 1/8 副本（`_SceneColor` / `sceneColorRT`），**按位移场
偏移后的坐标**采样它：

```
scene = tex(_SceneColor, snap6px(uv) + par)      # par = 位移场 × _DisplaceStrength
```

实测位移幅度（1920×1080、`_DisplaceStrength = 0.15`）：

```
|par_u|·W  最大 ≈ 131–137 px，中位 ≈ 25 px
|par_v|·H  最大 ≈  71–93 px，中位 ≈ 25 px
```

采样是 6 px 马赛克 + Point，所以红区里看到的是**被打碎成 6 px 方块、整体平移过的画面**。
这份 `scene` 作为颜色项混进红区的源颜色（`s2`），再以 `rgb*1 + dst*(1-alpha)` 合成——
所以红区内的画面"看起来被搬走/扭曲"了，红区外一点不动。

**"只扭曲一部分"靠的是掩码，不是内容识别**：位移只在 `alpha > 0` 的像素上可见，
而掩码只由 `blockAreaList` + 时间决定（与画面内容无关）。

> 想区分"取色用的帧"和"被叠加的帧"：`field.apply_block_field_scene(frame, t, groups,
> scene_frame=...)`。

### 为什么不需要音符/图层数据

官方这一步是屏幕空间的一次 Blit：`cmd.Blit(CameraTarget → sceneColorRT)` 取副本，
再用 `ActiveBlock` 材质 `Blit(null → CameraTarget)` 盖回去。它只需要"当前帧"和
`blockAreaList`，不需要知道下面画的是曲绘还是音符。"噪域在音符/ HUD 上面还是下面"
是**管线位置**问题（在哪一步做这次 Blit），不是数据问题。

## 5. 性能与路径选择

| 场景 | 用哪条 | 1080p |
|---|---|---|
| 实时预览/出片 | `GPURenderer` | 10–15 ms/帧（常见规模） |
| 逐像素对拍/回归 | `make_renderer`（CPU） | 0.08–1.3 s/帧 |
| 没有 GPU / 非 Windows | CPU 路径；GPU 需自带 EGL/glfw 上下文 | — |

细节见 [PERFORMANCE.md](PERFORMANCE.md)。