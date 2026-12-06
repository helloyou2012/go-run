# -*- coding: utf-8 -*-
"""用人工真值标定环形阈值分类器:扫描 RING_DENSITY / EDGE_COV / CANNY_LO。

用法: uv run python tools/tune_thresholds.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import go_board_recognizer as g  # noqa: E402

GT = {}
for p in tuple(str(i) for i in range(1, 11)):
    GT[p] = json.loads((ROOT / "data" / "truth" / f"{p}_corrected.json").read_text(encoding="utf-8"))["diagrams"]
IMGS = {p: g.imread_unicode(str(ROOT / "data" / "pages" / f"{p}.jpg")) for p in GT}


def score() -> tuple[int, int, float]:
    perfect = tot = 0
    accs = []
    for p, gt in GT.items():
        au = {d["index"]: d for d in g.recognize(IMGS[p])["diagrams"]}
        for d in gt:
            a = au.get(d["index"])
            G = np.array(d["matrix"])
            tot += 1
            if a and "matrix" in a:
                A = np.array(a["matrix"])
                if A.shape == G.shape:
                    acc = float(np.mean(A == G))
                    accs.append(acc)
                    if acc == 1.0:
                        perfect += 1
    return perfect, tot, float(np.mean(accs)) if accs else 0.0


def main() -> int:
    best = None
    for rd, ec, cl in itertools.product((2.0, 2.5, 3.0, 3.5, 4.0), (40, 55, 70), (20, 30, 40)):
        g.RING_DENSITY, g.EDGE_COV, g.CANNY_LO = rd, ec, cl
        pf, tot, ma = score()
        key = (pf, ma)
        if best is None or key > best[0]:
            best = (key, (rd, ec, cl))
        print(f"rd={rd} ec={ec} cl={cl}: perfect {pf}/{tot} meanacc {ma:.4f}")
    print("BEST", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())