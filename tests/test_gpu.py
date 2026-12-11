# -*- coding: utf-8 -*-
"""GPU 路径冒烟测试（没有可用 GL 时自动跳过）：

    python tests/test_gpu.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import noisefield as NF  # noqa: E402

BLOCKS = [
    {
        "topRightPercentage": {"x": 0.8, "y": 0.8},
        "bottomLeftPercentage": {"x": 0.2, "y": 0.2},
        "appearTime": 0.0, "enableTime": 0.2, "disableTime": 3.0, "disappearTime": 3.5,
        "isSubtract": False, "moveEvents": [], "scaleEvents": [], "rotateEvents": [],
    },
]


def main() -> int:
    if not NF.gpu_available():
        print("[skip] 当前环境没有可用 GL 上下文（需要 PyOpenGL + GPU/驱动）")
        return 0
    from noisefield.gpu import GPURenderer

    w, h = 480, 270
    base = np.zeros((h, w, 3), np.uint8)
    base[..., 2] = 40
    with GPURenderer(w, h) as r:
        a = r.render(base, 1.2, blocks=BLOCKS)
        b = r.render(base, 1.2, blocks=BLOCKS)
    assert a.shape == base.shape and a.dtype == np.uint8
    assert np.array_equal(a, b), "GPU 路径同输入两次结果不一致"
    changed = int((a != base).any(axis=2).sum())
    assert changed > 0, "GPU 路径没有产生任何像素变化"
    print("[ok] GPU 渲染覆盖 %d / %d 像素，确定性通过" % (changed, w * h))

    cpu = NF.make_renderer(BLOCKS).draw(base, 1.2)
    d = np.abs(cpu.astype(np.int16) - a.astype(np.int16))
    print("[info] CPU vs GPU：平均差 %.2f/255，最大差 %d" % (d.mean(), d.max()))
    print("\n全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())