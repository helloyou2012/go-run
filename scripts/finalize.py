# -*- coding: utf-8 -*-
"""以人工修正的 data/truth/N_corrected.json 为权威真值,产出最终坐标/SGF/ASCII。

用法: uv run python scripts/finalize.py
输出: out/final_<页>_<图号>.sgf 、out/final_<页>.json 、终端摘要
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from go_board_recognizer import build_result  # noqa: E402

TRUTH = ROOT / "data" / "truth"


def main() -> int:
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    grand = 0
    for p in tuple(str(i) for i in range(1, 11)):
        src = TRUTH / f"{p}_corrected.json"
        if not src.exists():
            print(f"跳过 {src}(不存在)")
            continue
        data = json.loads(src.read_text(encoding="utf-8"))
        finals = []
        for d in data["diagrams"]:
            m = np.array(d["matrix"], dtype=np.int8)
            r = build_result(m, d.get("bbox"))
            r["index"] = d["index"]
            r["size"] = d["size"]
            finals.append(r)
            (out / f"final_{p}_{d['index']}.sgf").write_text(r["sgf"] + "\n", encoding="utf-8")
            grand += 1
        (out / f"final_{p}.json").write_text(
            json.dumps({"page": p, "count": len(finals), "diagrams": finals}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"page {p}: {len(finals)} 图 -> out/final_{p}.json + out/final_{p}_<idx>.sgf")
    print(f"共 {grand} 个最终棋图坐标/SGF 已产出(以人工修正为准)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())