# -*- coding: utf-8 -*-
"""真实页回归基准:以人工修正 N_corrected.json 为真值,报告自动识别准确率。

仅报告(不强制 100%),用于衡量/驱动自动算法改进;同时校验真值文件结构合法。
运行: uv run python tests/test_real_truth.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_board_recognizer import recognize_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    tot = perfect = 0
    for p in tuple(str(i) for i in range(1, 11)):
        gt_path = ROOT / "data" / "truth" / f"{p}_corrected.json"
        img_path = ROOT / "data" / "pages" / f"{p}.jpg"
        if not gt_path.exists() or not img_path.exists():
            continue
        gt = json.loads(gt_path.read_text(encoding="utf-8"))["diagrams"]
        # 真值结构校验
        for d in gt:
            m = np.array(d["matrix"])
            assert m.shape == (d["size"][1], d["size"][0]), (p, d["index"], m.shape, d["size"])
            assert set(np.unique(m)) <= {0, 1, 2}
        au = {d["index"]: d for d in recognize_file(str(img_path))["diagrams"]}
        pp = pf = 0
        for d in gt:
            a = au.get(d["index"])
            G = np.array(d["matrix"])
            tot += 1
            pp += 1
            if a is None or "matrix" not in a:
                continue
            A = np.array(a["matrix"])
            if A.shape == G.shape and np.array_equal(A, G):
                perfect += 1
                pf += 1
        print(f"page {p}: 自动逐子全对 {pf}/{pp}")
    print(f"总计: 自动逐子全对 {perfect}/{tot}  (真值=人工修正)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())