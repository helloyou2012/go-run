# -*- coding: utf-8 -*-
"""人工校准 Web 工具的识别接口测试(不启动 HTTP 服务)。

运行: uv run python tests/test_edit_server.py
"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from edit_server import auto_align_payload, reclassify_payload, recognize_payload  # noqa: E402


def main() -> int:
    raw = (ROOT / "data" / "pages" / "1.jpg").read_bytes()
    payload = {
        "name": "1.jpg",
        "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode(),
        "size_hint": None,
    }
    res = recognize_payload(payload)

    assert res["count"] == 12, res["count"]
    assert len(res["diagrams"]) == 12, len(res["diagrams"])
    assert res["page_img"].startswith("data:image/jpeg;base64,"), "page_img"
    W, H = res["width"], res["height"]
    for d in res["diagrams"]:
        assert "error" not in d, d
        nx, ny = d["size"]
        assert len(d["matrix"]) == ny and len(d["matrix"][0]) == nx, d["index"]
        assert len(d["grid"][0]) == nx and len(d["grid"][1]) == ny, d["index"]
        assert all(-2 <= v <= W + 2 for v in d["grid"][0]), d["index"]
        assert all(-2 <= v <= H + 2 for v in d["grid"][1]), d["index"]
    print(f"✓ 校准工具接口: {res['count']} 个棋图,整页图 + 绝对格点")

    # 第 4 页 #10:自动对齐(按黑子中心) + 按当前格线重新分类
    raw4 = (ROOT / "data" / "pages" / "4.jpg").read_bytes()
    img4 = "data:image/jpeg;base64," + base64.b64encode(raw4).decode()
    res4 = recognize_payload({"name": "4.jpg", "image": img4, "size_hint": None})
    d10 = next(x for x in res4["diagrams"] if x["index"] == 10)
    aligned = auto_align_payload({"image": img4, "bbox": d10["bbox"], "grid": d10["grid"]})
    nx, ny = aligned["size"]
    assert len(aligned["matrix"]) == ny and len(aligned["matrix"][0]) == nx
    assert aligned["black_count"] > 0, aligned
    again = reclassify_payload({"image": img4, "bbox": d10["bbox"], "grid": aligned["grid"]})
    assert again["matrix"] == aligned["matrix"]
    print(f"✓ 自动对齐/重新分类: 第4页#10 -> {nx}×{ny}, 黑{aligned['black_count']} 白{aligned['white_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
