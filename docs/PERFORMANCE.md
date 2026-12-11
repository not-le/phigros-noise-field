# 性能

噪域的耗时几乎完全由**每帧被覆盖的面积**和**同时活动的块数**决定，不是由谱面总块数决定。
仓库里有两条路径：**CPU**（纯 numpy，参考/对拍/离线用）和 **GPU**（低分辨率掩码在 CPU、
全屏合成在 GPU，实时用）。

## 结论先说

实测机：**NVIDIA RTX 5060 Laptop GPU** + Ryzen 级 CPU，单线程，1080p。

| 情况（同时活动块数） | CPU 1280×720 | CPU 1920×1080 | GPU 1280×720 | **GPU 1920×1080** |
|---|---|---|---|---|
| 9 块（全屏大块） | 525 ms | 1305 ms | 5.5 ms | **10.0 ms（≈100 fps）** |
| 58 块（中小块） | 39 ms | 76 ms | 10.7 ms | **14.5 ms（≈69 fps）** |
| 115 块 | 593 ms | 1335 ms | 27.8 ms | 40.5 ms |
| 1398 块（极端压测，块很小） | 266 ms | 534 ms | 173 ms | 294 ms |

**GPU 比 CPU 快 30–130 倍**，1080p 常见规模能到 70–100 fps。

## GPU 路径是怎么分工的

```
CPU（每帧）                             GPU（每帧，1 个全屏三角形）
├── 块几何：move/scale/rotate 事件采样    └── Unlit/ActiveBlock 片元：
├── 1/8 屏的掩码 RT（6 张）+ compose       ├── compose / disabled 遮罩取样
├── EdgeMask 膨胀（2×1/8 屏）              ├── EdgeMask + BlockNoise1 撕边
└── 上传 5 张掩码纹理（3.4 ms @1080p）     ├── 位移场（_Time.x = t/20）
                                          ├── sceneColor 1/6 马赛克 → spark HSV
                                          ├── 白点/闪光
                                          └── Blend SrcAlpha OneMinusSrcAlpha
```

1080p、9 块时的拆分：**CPU 侧掩码 3.35 ms + GPU 合成 ≈6.9 ms**（读回 `glReadPixels`
也在这 6.9 ms 里，占不小比重）。

活动块极多时（1398 块）瓶颈回到 CPU 的块几何和 1/8 屏光栅化上——这部分可以进一步用
`noisefield/field_gpu.py` 里的 `GLBlockMasks`（整套掩码链的 GLSL）搬到 GPU，但那条路径
在亚像素上和 CPU 光栅化有 1 texel 的差，参考实现默认也是关的。

## CPU 路径实测

| 谱面（峰值同时活动块） | 1280×720 | 1920×1080 |
|---|---|---|
| 9 块（全屏大块） | 525 ms | 1305 ms |
| 58 块（中小块） | 39 ms | 76 ms |
| 90 块 | 127 ms | 308 ms |
| 115 块 | 593 ms | 1335 ms |
| 1398 块（极端压测） | 266 ms | 534 ms |

全 25 张带噪域的谱面里，同时活动块数峰值 **中位 8 / 90 分位 77 / 最大 1398**。

耗时构成（720p、9 块那次 `cProfile`）：

```
active_block    311 ms   ← 全屏合成（compose/effect/spark/scene 的取样与混合）→ GPU 上这步 ≈6.9 ms
preview_fill    156 ms   ← 块内噪波纹理填充
_sample × 11    134 ms   ← 采样器（Point/Mirror/Clamp 语义下的索引 + 取值）
_displace_field 113 ms   ← 位移场
```

## CPU 与 GPU 的逐像素差异

同一帧分别走 CPU / GPU：

| 规模 | 平均差 | 最大差 | 说明 |
|---|---|---|---|
| 480×270（测试块） | 2.2/255 | 204 | 结构一致 |
| 1280×720（真实谱面） | 4.6/255 | 149 | 颗粒点位不同 |
| 1920×1080（真实谱面） | 13/255 | 187 | 差异集中在颗粒/马赛克取样 |

差异**只出现在颗粒（颗粒相位、马赛克格取样）上**：几何、边缘、亮度、颜色分布一致
（亮区亮度比中位数 1.000）。原因是 CPU 用 numpy/cv2 的 `remap` 取样、GPU 用 `texelFetch`，
两者的采样点位在放大到全屏后不是逐像素对齐的。要逐字节对齐请用 CPU 路径。

## 复现

```bash
# GPU（自动挑"同时活动块最多"的时刻，并和 CPU 对一次逐像素差）
python examples/bench_gpu.py --chart path/to/Chart_IN.json --res 1920x1080

# CPU
python examples/bench_cpu.py --chart path/to/Chart_IN.json --res 1920x1080
```

## 建议

1. **实时出片走 GPU**：`GPURenderer(w, h)`，1080p 常见规模 70–100 fps。
2. **只在有噪域的时间段调用**：`should_render("auto", chart)`，没噪域时直接跳过。
3. **要逐像素对齐（对拍/回归）走 CPU**：GPU 的颗粒相位与 CPU 不完全一致。
4. **Linux/macOS**：`noisefield.glctx` 只有 Windows/WGL 实现；其它平台用 EGL/glfw/moderngl
   建好上下文后，把 `gl=OpenGL.GL` 传给 `GPURenderer(..., gl=...)`。