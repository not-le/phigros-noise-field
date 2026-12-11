# -*- coding: utf-8 -*-
"""示例 1：渲染单帧噪域。

    python examples/render_still.py --t 2.4 --out out/still.png

背景是程序生成的渐变＋几何图形（噪域叠在**任何** RGB 帧上，和渲染器无关）。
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

HERE = os.path.dirname(os.path.abspath(__file__))


def make_background(w: int, h: int) -> np.ndarray:
    """和游戏无关的示意背景：斜向渐变 + 同心圆 + 网格。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    band = 0.5 + 0.5 * np.sin(r * 26.0 - 1.2)
    frame = np.stack([
        40 + 150 * (1 - u) + 40 * band,
        30 + 90 * v + 30 * band,
        70 + 120 * u + 20 * band,
    ], axis=-1)
    grid = (((xx % 80) < 1.2) | ((yy % 80) < 1.2)).astype(np.float32)
    frame += (grid * 26.0)[..., None]
    return np.clip(frame, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=2.4, help="谱面时间（秒）")
    ap.add_argument("--size", default="1280x720", help="WxH")
    ap.add_argument("--blocks", default=os.path.join(HERE, "sample_blocks.json"))
    ap.add_argument("--noise-mode", default="on", choices=("on", "auto", "off"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "still.png"))
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    with open(a.blocks, encoding="utf-8") as fh:
        data = json.load(fh)
    blocks = data.get("blockAreaList", data)

    base = make_background(w, h)
    renderer = NF.make_renderer(blocks)
    out = renderer.draw(base.copy(), a.t, noise_mode=a.noise_mode)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(out).save(a.out)
    changed = float((out != base).any(axis=2).mean()) * 100.0
    print("[still] t=%.3f  %d 个方块  噪域覆盖 %.1f%%  →  %s"
          % (a.t, len(renderer.blocks), changed, os.path.abspath(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())