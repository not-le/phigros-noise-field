# 性能

红区（`blockAreaList`）的耗时几乎完全由**每帧被覆盖的面积**和**同时活动的块数**决定，
不是由谱面总块数决定。下面是实测数据与测量方法。

## 结论先说

| 路径 | 1920×1080 满屏红区 | 说明 |
|---|---|---|
| 本仓库 CPU 路径 | **≈1300 ms/帧** | 纯 numpy，参考/离线可用，实时不行 |
| GPU 路径（参考实现，同一套算法） | **≈23 ms/帧**（整帧 38.9 ms，关掉红区 16.2 ms） | 见文末"GPU"一节 |

差距约 **50 倍**。所以：**要实时出片就用 GPU；CPU 路径只适合离屏渲染、截图、单元测试。**

## CPU 路径实测

测试机：Ryzen 级 x86-64，单线程，`numpy` + `Pillow` + `opencv-python`。
数据来自 5 张官方谱面里"同时活动块数峰值"最高的时刻（共 25 张谱面带红区）。

| 谱面（峰值同时活动块） | 1280×720 | 1920×1080 |
|---|---|---|
| 9 块（全屏大块） | 525 ms | **1305 ms** |
| 58 块（中小块） | 39 ms | 76 ms |
| 90 块 | 127 ms | 308 ms |
| 115 块 | 593 ms | 1335 ms |
| 1398 块（极端压测，块很小） | 266 ms | 534 ms |

全 25 张谱面的**同时活动块数峰值**分布：

```
中位 8 块 · 90 分位 77 块 · 最大 1398 块
```

也就是说：中位情况只有个位数块同时活动，但如果这些块铺满屏幕，CPU 路径仍然是
**秒级/帧**——瓶颈在全分辨率的合成与位移采样，不在块数。

耗时构成（720p、9 块那次 `cProfile`）：

```
active_block   311 ms   ← 全屏合成（compose/effect/spark/scene 的取样与混合）
preview_fill   156 ms   ← 块内噪波纹理填充
_sample × 11   134 ms   ← 采样器（Point/Mirror/Clamp 语义下的索引 + 取值）
_displace_field 113 ms  ← 位移场
```

## GPU

同一套算法在参考实现的 GL 后端上跑（同一张极端谱面、同一时刻、`--jobs 1`）：

| 分辨率 | 整帧（关红区） | 整帧（开红区） | 红区增量 |
|---|---|---|---|
| 1280×720 | 44.6 ms | 69.1 ms | **≈24.5 ms** |
| 1920×1080 | 16.2 ms | 38.9 ms | **≈22.7 ms** |

* 这里的"整帧"包含音符/判定线/背景等，所以看**增量**才是红区的开销。
* 增量基本不随分辨率变化 ⇒ 瓶颈在 CPU 侧的块几何准备 + 每帧上传，而不是填充率；
  若把几何也搬到 GPU（实例化 + 一次 draw），还能再降。
* 本仓库的 `noisefield/field_gpu.py` 提供**整条掩膜链的 GLSL**（cover / UV / down /
  max / threshold / dilate / edge）与 `gpu_inputs()` 的 uniform/贴图打包，可以接进自己的
  GL/Vulkan/WebGL 管线；它**不**包含 GL 上下文与最终全屏合成的驱动代码（那部分在参考
  渲染器里，尚未迁进本仓库）。

## 建议

1. **只在有红区的时间段调用**：`should_render("auto", chart)`，没红区的谱面/时间段直接跳过
   （空转成本 <1 ms）。
2. **实时场景走 GPU**：CPU 路径再优化也到不了 60 fps。
3. **离屏批量渲染**（导出视频）可以用 CPU 路径，但建议只对红区出现的那几秒调用，
   或者直接用 GPU。

## 复现

```bash
# 本仓库 CPU 路径（会自动挑该谱面"同时活动块最多"的时刻）
python examples/bench_cpu.py --chart path/to/Chart_IN.json --res 1920x1080
```

GPU 数据来自参考实现（Phigros 渲染器）的 GL 后端；同一段渲染两遍（`--noise-field on/off`）
取差值：

```bash
python tools/render_video.py --chart path/to/Chart_AT.json --backend gl \
    --noise-field on  --start 123.5 --duration 0.5 --jobs 1 --no-audio --out on.mp4
python tools/render_video.py --chart path/to/Chart_AT.json --backend gl \
    --noise-field off --start 123.5 --duration 0.5 --jobs 1 --no-audio --out off.mp4
```

（第二条命令的 `render` 行给出"关红区"的整帧耗时，两者相减即红区增量。）