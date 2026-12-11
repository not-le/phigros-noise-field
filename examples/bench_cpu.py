# -*- coding: utf-8 -*-
"""CPU 路径每帧耗时基准。

    python examples/bench_cpu.py --chart path/to/Chart_IN.json
    python examples/bench_cpu.py --chart path/to/Chart_AT.json --res 1920x1080 --frames 5

会自动扫一遍谱面，挑"同时活动块数最多"的时刻来测（噪域耗时与块数/覆盖面积强相关，
随机取时间点会测到 0 块的空转）。GPU 数据见 docs/PERFORMANCE.md。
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


def load_blocks(path: str):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, list):                        # RPE 数组格式
        d = next((x for x in d if isinstance(x, dict) and "blockAreaList" in x), {})
    return d.get("blockAreaList") or []


def densest_time(blocks) -> tuple[float, int]:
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
    ap.add_argument("--chart", required=True, help="谱面 JSON（官方格式）")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--frames", type=int, default=3)
    a = ap.parse_args()

    w, h = (int(x) for x in a.res.lower().split("x"))
    blocks = load_blocks(a.chart)
    areas = NF.parse_block_areas(blocks)
    if not areas:
        print("这张谱面没有 blockAreaList（噪域）")
        return 1
    t, peak = densest_time(areas)
    print("谱面块总数 %d，最密集时刻 t=%.1f s（活动 %d 块），分辨率 %dx%d"
          % (len(areas), t, peak, w, h))

    r = NF.make_renderer(blocks)
    frame = np.zeros((h, w, 3), np.uint8)
    frame[..., 2] = 40
    r.draw(frame.copy(), t)                          # 预热（建缓存）
    t0 = time.perf_counter()
    for i in range(a.frames):
        r.draw(frame.copy(), t + i / 60.0)
    ms = (time.perf_counter() - t0) / a.frames * 1000
    print("CPU 每帧 %.1f ms  （%.1f fps）" % (ms, 1000.0 / ms if ms > 0 else 0.0))
    print("提示：实时出片请用 GPU，对比数据见 docs/PERFORMANCE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())