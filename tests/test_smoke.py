# -*- coding: utf-8 -*-
"""冒烟测试（无第三方测试框架依赖）：

    python tests/test_smoke.py

覆盖：导入、解析、确定性、subtract 语义、关闭模式、贴图目录加载。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import noisefield as NF  # noqa: E402

BLOCKS = [
    {
        "topRightPercentage": {"x": 0.8, "y": 0.8},
        "bottomLeftPercentage": {"x": 0.2, "y": 0.2},
        "appearTime": 0.0, "enableTime": 0.5, "disableTime": 3.0, "disappearTime": 3.5,
        "isSubtract": False, "moveEvents": [], "scaleEvents": [], "rotateEvents": [],
    },
    {
        "topRightPercentage": {"x": 0.45, "y": 1.0},
        "bottomLeftPercentage": {"x": 0.0, "y": 0.0},
        "appearTime": 0.0, "enableTime": 0.0, "disableTime": 3.0, "disappearTime": 3.5,
        "isSubtract": True, "moveEvents": [], "scaleEvents": [], "rotateEvents": [],
    },
]


def bg(w=320, h=180):
    f = np.zeros((h, w, 3), np.uint8)
    f[..., 0] = 12
    f[..., 1] = 18
    f[..., 2] = 30
    return f


def main() -> int:
    # 1) 解析
    chart = NF.Chart(BLOCKS)
    assert len(chart.blocks) == 2, len(chart.blocks)
    assert NF.has_block_areas(chart) is True

    # 2) 渲染有变化
    base = bg()
    r = NF.make_renderer(BLOCKS)
    out = r.draw(base.copy(), 1.2)
    changed = int((out != base).any(axis=2).sum())
    assert changed > 0, "噪域没有产生任何像素变化"
    print("[ok] 渲染覆盖像素 %d / %d" % (changed, base.shape[0] * base.shape[1]))

    # 3) 确定性（同输入逐字节一致）
    out2 = NF.make_renderer(BLOCKS).draw(bg(), 1.2)
    assert np.array_equal(out, out2), "同参数两次渲染结果不一致"
    print("[ok] 确定性")

    # 4) 关闭模式不改帧
    same = NF.apply_frame(base.copy(), BLOCKS, 1.2, noise_mode="off")
    assert np.array_equal(same, base)
    print("[ok] noise_mode=off")

    # 5) 贴图加载（仓库自带 anchors/噪波图）
    mats = NF.load_materials()
    assert mats is not None
    assert mats.noise is not None and mats.spark is not None and mats.displace is not None
    print("[ok] 贴图: noise%s spark%s displace%s"
          % (mats.noise.shape, mats.spark.shape, mats.displace.shape))

    # 6) subtract 块会改变普通块的结果（不是简单叠加）：差异只应出现在左半屏
    only = NF.make_renderer(BLOCKS[:1]).draw(bg(), 1.2)
    with_sub = NF.make_renderer(BLOCKS).draw(bg(), 1.2)
    diff = (only != with_sub).any(axis=2)
    assert diff.any(), "subtract 块没有产生任何影响"
    w = diff.shape[1]
    left = diff[:, : w // 2].sum()
    right = diff[:, w // 2:].sum()
    assert left > right, (int(left), int(right))
    print("[ok] subtract: 差异 %d 像素，其中左半屏 %d" % (int(diff.sum()), int(left)))

    print("\n全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())