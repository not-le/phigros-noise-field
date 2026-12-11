# 噪域渲染 · Phigros `blockAreaList` 独立实现

> **噪域**是官方名称（谱面 JSON 顶层字段 `blockAreaList`），社区通称 **「红区」**。
> 本仓库/包名的 `noise field` 就是「噪域」的直译。

把谱面里顶层的 **`blockAreaList`（噪域 / 红区）** 渲染成屏幕上的红雾、颗粒、
闪光与描边遮罩，并叠加到任意 RGB 帧上。

两条路径，**都不依赖任何渲染器主干**，输入是一帧 `(H, W, 3) uint8`、输出还是同一帧：

| 路径 | 依赖 | 用途 | 1080p 耗时（常见规模） |
|---|---|---|---|
| **CPU** `make_renderer` | `numpy` + `Pillow` | 对拍、截图、逐像素回归 | 0.08–1.3 s/帧 |
| **GPU** `GPURenderer` | `PyOpenGL` | 实时出片 | **10–15 ms/帧（70–100 fps）** |

GPU 路径把低分辨率掩码留在 CPU（3.4 ms）、全屏合成搬进一个片元着色器（≈6.9 ms）。

![预览](docs/preview.png)

> 上图：示例数据在 t = 0.9 s / 2.4 s / 4.2 s 的三帧。左下的洞是被 `isSubtract` 块挖掉的，
> 右上是 `moveEvents` + `scaleEvents` + `rotateEvents` 中正在移动的块。

## 特性

* **按官方链路逐 Pass 复刻**：7 台相机 / 13 张 RenderTexture / 6 个材质，公式逐行来自
  反汇编 + shader 原文（见 [docs/ALGORITHM.md](docs/ALGORITHM.md)），不是观感近似。
* 完整事件语义：`appearTime` / `enableTime` / `disableTime` / `disappearTime`、
  `moveEvents`（`endPosition`）、`scaleEvents`（`scale` + `anchor`）、
  `rotateEvents`（`rotation` + `anchor`）、`isSubtract`，以及官方 16 种缓动。
* 官方贴图语义：`FD_Noise_00000`（噪声）、`PointNoise`（白点/闪光）、`BlockNoise1`
  （位移场 + 颗粒）、`Block`（描边/遮罩），全部按 APK 里读出的 `FilterMode` / `WrapMode`
  采样（Point + Mirror/Clamp）。
* **确定性**：同一 `(frame, blocks, t, w, h)` 逐字节一致，方便做帧级回归测试。
* 缺失贴图时自动退回固定种子的程序化噪声，不会崩。

## 安装

```bash
git clone https://github.com/not-le/phigros-noise-field.git
cd phigros-noise-field
pip install numpy pillow            # 必需
pip install PyOpenGL                # GPU 路径（实时）需要
pip install opencv-python-headless  # 可选：CPU 路径 remap/缩放快 ~10 倍
pip install av                      # 可选：examples/render_clip.py 直接出 mp4
```

或用 pip 装成本地包：

```bash
pip install -e .
```

## 快速开始

```python
import numpy as np
from noisefield import apply_frame

# 谱面 JSON 里的 blockAreaList 原样传进来（list[dict]）
blocks = [
    {
        "topRightPercentage":   {"x": 0.72, "y": 0.78},
        "bottomLeftPercentage": {"x": 0.28, "y": 0.22},
        "appearTime": 0.0, "enableTime": 0.6, "disableTime": 3.6, "disappearTime": 4.4,
        "isSubtract": False,
        "moveEvents":   [{"time": 0.0, "endPosition": {"x": 0.5, "y": 0.5}}],
        "scaleEvents":  [],
        "rotateEvents": [],
    },
]

frame = np.zeros((1080, 1920, 3), np.uint8)   # 你渲染好的一帧
out   = apply_frame(frame, blocks, t=1.5)    # t = 谱面时间（秒）
```

逐帧渲染同一张谱面时用带缓存的渲染器（更快）：

```python
from noisefield import make_renderer

r = make_renderer(blocks, offset=-0.08)      # offset = 谱面 offset（秒）
for i in range(300):
    frame = r.draw(frame, t=i / 60.0)        # 原地绘制并返回
```

GPU 路径（实时）：

```python
from noisefield import GPURenderer

with GPURenderer(1920, 1080) as r:            # 内部自己建离屏 GL 上下文
    frame = r.render(frame, t=12.5, blocks=blocks)   # 1080p 约 10 ms/帧

# 已经自己的 GL 上下文（引擎里）：GPURenderer(1920, 1080, gl=OpenGL.GL)
```

跑仓库自带示例：

```bash
python examples/render_still.py     --t 2.4 --out out/still.png
python examples/render_still_gpu.py --t 2.4 --out out/still_gpu.png
python examples/render_clip.py  --t0 0.6 --t1 5.4 --fps 30 --out out/clip.mp4
python tests/test_smoke.py                   # 冒烟测试，无第三方测试框架依赖
```

## 接进自己的渲染器

只要"一帧 → 一帧"，输入契约很小：

```python
frame = my_renderer.render(t)                              # (H,W,3) uint8，HUD 都已经画完
frame = noisefield.apply_frame(frame, blockAreaList, t)     # 噪域叠上去（CPU）
# 或 frame = gpu.render(frame, t, blocks=blockAreaList)      # GPU
```

* 只要 `blockAreaList` 那一小段数据（字段清单见 [docs/INTEGRATION.md](docs/INTEGRATION.md)），
  不需要音符/BPM/曲绘/音频；
* 管线位置：**整帧后处理之后、超采样降采样之前**（官方在 `AfterEverything` 合成，会盖住 HUD）；
* 实测：同一分辨率下，把本包叠到「主干去噪域」的帧上，和「主干带噪域」的帧**逐字节相同**
  （mean 0 / max 0）；分辨率或层序不同才会出现几个色阶的差；
* 曲绘**不会被扭曲**（只被覆盖 + 取色，实测 subtract 洞内与原帧逐字节相同）。

## API

| 名字 | 说明 |
|---|---|
| `Chart(block_area_list, offset=0.0)` | 最小谱面容器（只需要 `blockAreaList` 与 `offset`） |
| `apply_frame(frame, blocks, t, projector=None, noise_mode="on")` | 纯函数：返回叠加噪域后的**新帧** |
| `make_renderer(blocks, offset=0.0, noise_mode="on")` | 带缓存的 `BlockAreaRenderer` |
| `renderer.draw(frame, tc, noise_mode=None)` | 原地绘制，`tc` 为**已含 offset** 的谱面时间 |
| `renderer.samples(tc, w, h)` | 该时刻活动块的几何采样（调试用） |
| `parse_block_areas(raw_list)` | `blockAreaList` → `BlockArea` 列表（容错，坏块跳过） |
| `block_state(block, t)` | 某时刻状态：`appear` / `enable` / `disable` / `None` |
| `set_asset_dir(path)` | 换贴图目录（也可用环境变量 `NOISEFIELD_ASSETS`） |
| `GPURenderer(w, h, gl=None)` | GPU 合成器；`render(frame, t, blocks=...)` 返回新帧 |
| `gpu_available()` | 当前环境能否建出 GL 上下文（不抛异常） |

`noise_mode`：`on` 强制叠加 / `auto` 谱面没有噪域时自动跳过 / `off` 直接返回原帧。

## 数据与贴图

```
assets/block/
├── materials.json            # 从 APK 材质里读出的 uniform 真值（ActiveBlock / BlockCompose）
├── BlockNoise1_raw.npy       # 256² 位移场 + 颗粒（float32, 0..1）
├── FD_Noise_00000_raw.npy    # 256² 噪声（float32, 0..1）
├── PointNoise_raw.npy        # 128² 白点/闪光（float32, 0..1）
└── Block_raw.npy             # 32² 描边遮罩（float32, 0..1）
```

* 贴图是**逐位精确**的 0..1 浮点缓存；想换成自己从 APK 导出的 PNG，把同名 PNG 丢进
  `assets/block/` 并在代码里删掉 `.npy`（或 `set_asset_dir()` 指到新目录），
  加载器会退到 `png / 255`（8 bit 量化，差 ≤ 1/255）。
* `materials.json` 里的 `floats` / `colors` 会覆盖代码内的缺省参数；删掉它也能跑（用内置缺省）。

## 与官方链路的对应

| 官方（`BlockRender`） | 本仓库 |
|---|---|
| `normalBlockCamera` / `subtractBlockCamera` | `field.block_compose_pass0` |
| `disabledNormal/SubtractBlockCamera`（ReadyBlock） | `field.block_compose_pass1` |
| `BlockCompose` 材质两 Pass | `field.block_compose_pass0/1` |
| `EdgeMask` + 9 邻域膨胀 | `field.edge_mask` |
| `ActiveBlock` 全屏合成（含 sceneColor 颗粒、spark 白点） | `field.active_block` / `apply_block_field` |
| `UpdateBlockInfo` / `Interpolate*Event` | `area.block_state` / `area.sample_block` |

细节、公式与证据见 [docs/ALGORITHM.md](docs/ALGORITHM.md)。

> 源码注释里出现的 `audit/…`、`[F:nnn]` 是本实现追溯用的**内部取证文件名**与 GLSL 行号，
> 仓库内不复现这些文件；取证方法与关键地址见 [docs/PROVENANCE.md](docs/PROVENANCE.md)。

## 已知差异

* 官方 RT 是 `R16G16B16A16_SFloat`（半浮点），这里是 `float32`：数值精度更高，输出可能
  在阈值附近有 ≤1/255 的差。
* `touchBlockRT`（手指触摸交互）只保留了数据通路，示例里不触发。
* GPU 路径（`GPURenderer`）与 CPU 路径**结构、亮度、颜色一致**，但颗粒/马赛克的取样点位
  不同（CPU 用 numpy/cv2 `remap`，GPU 用 `texelFetch`），1080p 平均差约 13/255。要逐像素
  对齐请用 CPU 路径。
* `noisefield/glctx.py` 的离屏上下文是 **Windows/WGL** 实现；Linux/macOS 请用 EGL/glfw/
  moderngl 建上下文后，把 `gl=OpenGL.GL` 传给 `GPURenderer`。
* 本仓库只含噪域，不含音符/判定线/后处理等渲染器其它部分。

## 性能

噪域耗时主要看**每帧被覆盖的面积**（不是谱面总块数）。实测（RTX 5060 Laptop + Ryzen 级 CPU，
1080p，同时活动块数见括号）：

| 情况 | CPU | **GPU** |
|---|---|---|
| 9 块（全屏大块） | 1305 ms | **10.0 ms（≈100 fps）** |
| 58 块（中小块） | 76 ms | **14.5 ms（≈69 fps）** |
| 115 块 | 1335 ms | 40.5 ms |
| 1398 块（极端压测） | 534 ms | 294 ms |

* 全 25 张带噪域的谱面里，同时活动块数峰值 **中位 8 / 90 分位 77 / 最大 1398**。
* GPU 路径 1080p 常见规模 **70–100 fps**；CPU 路径适合对拍/截图（满屏噪域 1.3 s/帧）。
* 只在有噪域的时间段调用（`should_render("auto", chart)`）可把空转成本压到 <1 ms。

耗时构成、CPU/GPU 逐像素差异（颗粒相位不同，结构一致）与复现命令见
[docs/PERFORMANCE.md](docs/PERFORMANCE.md)；自己测：

```bash
python examples/bench_gpu.py --chart path/to/Chart_IN.json --res 1920x1080
python examples/bench_cpu.py --chart path/to/Chart_IN.json --res 1920x1080
```

## 目录结构

```
noisefield/__init__.py    公开 API（Chart / apply_frame / make_renderer / set_asset_dir）
noisefield/area.py        解析 blockAreaList、状态机/事件采样、CPU 光栅化与缓存
noisefield/field.py       4 路 RT + BlockCompose 两 Pass + EdgeMask + ActiveBlock 合成
noisefield/field_gpu.py   GLSL 生成 + numpy 参考实现（掩码链的 GPU 版，可选）
noisefield/field_gl.py    全屏合成片元着色器（Unlit/ActiveBlock 的 GLSL 实现）
noisefield/gpu.py         GPU 驱动：帧缓冲 + 上传掩码 + 读回（GPURenderer）
noisefield/glctx.py       离屏 GL 上下文（Windows/WGL，纯 ctypes）
assets/block/             材质参数 + 4 张官方贴图（0..1 浮点）
examples/                 单帧 / 视频 / GPU 单帧 / CPU & GPU 基准 / 示例数据
docs/ALGORITHM.md         逐 Pass 算法与坐标/采样约定
docs/PROVENANCE.md        这些常量是怎么从游戏里读出来的（方法与地址）
docs/INTEGRATION.md       接进自己渲染器的契约、管线位置、一致性验证
docs/PERFORMANCE.md       CPU/GPU 实测数据、耗时构成、复现命令
tests/test_smoke.py       CPU 路径冒烟测试
tests/test_gpu.py         GPU 路径冒烟测试（无 GL 自动跳过）
```

## 素材来源与版权

* 代码与文档为原创（MIT）。其中涉及的游戏内部数值、材质参数与 4 张贴图是从
  **Phigros 4.1.0.1（Android, arm64）** 的安装包里读出的，用于**互操作与逆向研究**；
  这些素材的版权归 **Pigeon Games / Phigros 开发组**，不在 MIT 范围内，详见
  [THIRD_PARTY.md](THIRD_PARTY.md)。删掉 `assets/block/` 即可退回程序化噪声（观感不同但能跑）。
* 示例数据 `examples/sample_blocks.json` 为人工合成，不含任何官方谱面内容。

## 协议

[MIT](LICENSE) © 2026 not-le