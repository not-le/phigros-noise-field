# -*- coding: utf-8 -*-
"""GPU 路径每帧耗时基准（顺便给出 CPU 侧掩码 / GPU 合成的拆分）。

    python examples/bench_gpu.py --chart path/to/Chart_IN.json --res 1920x1080

数据会同时和同一时刻的 CPU 路径做对比（平均差 / 最大差），确认 GPU 没有画错。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import noisefield as NF  # noqa: E402
from noisefield import area as _area  # noqa: E402
from noisefield import field as _field  # noqa: E402
from noisefield.gpu import GPURenderer, gpu_available  # noqa: E402


def load_blocks(path: str):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, list):
        d = next((x for x in d if isinstance(x, dict) and "blockAreaList" in x), {})
    return d.get("blockAreaList") or []


def densest_time(blocks):
    end = max((b.disappear_time for b in blocks if b.disappear_time != float("inf")), default=0.0)
    best_t, best_n = 0.0, -1
    t = 0.0
    while t <= end:
        n = sum(1 for b in blocks if NF.block_state(b, t) is not None)
        if n > best_n:
            best_t, best_n = t, n
        t += 0.5
    return best_t, max(best_n, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chart", required=True)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--no-compare", action="store_true", help="跳过与 CPU 的逐像素对比")
    a = ap.parse_args()

    if not gpu_available():
        print("当前环境建不出 GL 上下文（需要 PyOpenGL + 可用的 GPU/驱动）")
        return 1
    w, h = (int(x) for x in a.res.lower().split("x"))
    blocks = load_blocks(a.chart)
    areas = NF.parse_block_areas(blocks)
    if not areas:
        print("这张谱面没有 blockAreaList（噪域）")
        return 1
    t, peak = densest_time(areas)
    print("谱面块总数 %d，最密集时刻 t=%.1f s（活动 %d 块），分辨率 %dx%d"
          % (len(areas), t, peak, w, h))

    frame = np.zeros((h, w, 3), np.uint8)
    frame[..., 2] = 40
    chart = NF.Chart(blocks)

    with GPURenderer(w, h) as r:
        r.render(frame, t, blocks=blocks)                       # 预热
        n = max(1, a.frames)
        t0 = time.perf_counter()
        for i in range(n):
            r.render(frame, t + i / 60.0, blocks=blocks)
        gpu_ms = (time.perf_counter() - t0) / n * 1000

        # CPU 侧低分辨率掩码（= GPU 路径里仍留在 CPU 的那部分）
        t0 = time.perf_counter()
        for i in range(n):
            tc = t + i / 60.0
            groups = _area.block_groups(chart, tc, w, h, _field)
            _field.gpu_inputs(tc, groups, w, h, r.materials)
        prep_ms = (time.perf_counter() - t0) / n * 1000

    print("GPU 每帧 %.2f ms（%.0f fps）" % (gpu_ms, 1000.0 / gpu_ms))
    print("  其中 CPU 侧掩码 %.2f ms，GPU 合成 ≈ %.2f ms"
          % (prep_ms, max(0.0, gpu_ms - prep_ms)))

    if not a.no_compare:
        cpu = NF.make_renderer(blocks).draw(frame, t)
        with GPURenderer(w, h) as r2:
            gpu = r2.render(frame, t, blocks=blocks)
        d = np.abs(cpu.astype(np.int16) - gpu.astype(np.int16))
        print("CPU vs GPU：平均差 %.2f/255，最大差 %d，>16 的像素 %.3f%%"
              % (d.mean(), d.max(), float((d.max(axis=2) > 16).mean()) * 100.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())