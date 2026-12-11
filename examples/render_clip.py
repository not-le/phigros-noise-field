# -*- coding: utf-8 -*-
"""示例 2：渲染一段噪域动画。

    python examples/render_clip.py --t0 0.4 --t1 5.6 --fps 30 --out out/clip.mp4

优先用 PyAV 编码 mp4；没装 PyAV 时自动退回 PNG 序列（out/clip/frame_0000.png ...）。
每一帧都是纯函数结果，同一参数重复渲染逐字节一致。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import noisefield as NF  # noqa: E402
from render_still import make_background  # noqa: E402  （同目录）

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=float, default=0.4)
    ap.add_argument("--t1", type=float, default=5.6)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--blocks", default=os.path.join(HERE, "sample_blocks.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "clip.mp4"))
    ap.add_argument("--gpu", action="store_true", help="用 GPU 路径（需要 PyOpenGL）")
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    with open(a.blocks, encoding="utf-8") as fh:
        data = json.load(fh)
    blocks = data.get("blockAreaList", data)

    base = make_background(w, h)
    if a.gpu:
        from noisefield.gpu import GPURenderer
        gpu = GPURenderer(w, h)
        draw = lambda t: gpu.render(base, t, blocks=blocks)      # noqa: E731
    else:
        renderer = NF.make_renderer(blocks)
        draw = lambda t: renderer.draw(base.copy(), t)           # noqa: E731
    n = max(1, int(round((a.t1 - a.t0) * a.fps)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    try:
        import av
    except ImportError:
        av = None

    if av is None:
        seq_dir = os.path.splitext(a.out)[0]
        os.makedirs(seq_dir, exist_ok=True)
        for i in range(n):
            Image.fromarray(draw(a.t0 + i / a.fps)).save(
                os.path.join(seq_dir, "frame_%04d.png" % i))
        print("[clip] 未安装 PyAV，已输出 %d 张 PNG → %s" % (n, os.path.abspath(seq_dir)))
        return 0

    container = av.open(a.out, "w")
    stream = container.add_stream("libx264", rate=int(round(a.fps)))
    stream.width, stream.height = w, h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "medium"}
    for i in range(n):
        frame = draw(a.t0 + i / a.fps)
        for pkt in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    print("[clip] %d 帧  %.2f–%.2f s  (%s)  →  %s"
          % (n, a.t0, a.t1, "GPU" if a.gpu else "CPU", os.path.abspath(a.out)))
    if a.gpu:
        gpu.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())