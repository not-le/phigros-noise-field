# -*- coding: utf-8 -*-
"""示例 3：GPU 路径渲染单帧。

    python examples/render_still_gpu.py --t 2.4 --out out/still_gpu.png

需要 PyOpenGL（Windows 上不用装 glfw/moderngl，上下文由 noisefield.glctx 用 ctypes 建）。
Linux/macOS 请先用 EGL/glfw/moderngl 建好上下文，再把 ``gl=OpenGL.GL`` 传给 GPURenderer。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from noisefield.gpu import GPURenderer  # noqa: E402
from render_still import make_background  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=2.4)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--blocks", default=os.path.join(HERE, "sample_blocks.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "still_gpu.png"))
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    with open(a.blocks, encoding="utf-8") as fh:
        data = json.load(fh)
    blocks = data.get("blockAreaList", data)

    base = make_background(w, h)
    with GPURenderer(w, h) as r:
        out = r.render(base, a.t, blocks=blocks)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(out).save(a.out)
    print("[still-gpu] t=%.3f  噪域覆盖 %.1f%%  →  %s"
          % (a.t, float((out != base).any(axis=2).mean()) * 100.0,
             os.path.abspath(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())