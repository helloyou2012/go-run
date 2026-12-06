# -*- coding: utf-8 -*-
"""生成目视核对图:每个棋图 左=原图裁剪 / 右=按识别结果重建的棋盘。

用法: uv run python scripts/verify.py [图片…]
默认处理 data/pages/1.jpg ~ 10.jpg。
输出: out/verify_<名>.png  (另含 out/<名>.debug.png 叠加圈图)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from go_board_recognizer import imread_unicode, imwrite_unicode, recognize_file  # noqa: E402


def render_matrix(matrix: np.ndarray, cell: int) -> np.ndarray:
    """按矩阵干净重绘:白底灰线,黑子实心、白子描边(不含星位,仅比对棋子)。"""
    ny, nx = matrix.shape
    margin = int(0.5 * cell) + 1
    w = (nx - 1) * cell + 2 * margin
    h = (ny - 1) * cell + 2 * margin
    img = np.full((h, w, 3), 255, np.uint8)
    for k in range(nx):
        p = margin + k * cell
        cv2.line(img, (p, margin), (p, h - margin - 1), (150, 150, 150), 1)
    for k in range(ny):
        p = margin + k * cell
        cv2.line(img, (margin, p), (w - margin - 1, p), (150, 150, 150), 1)
    r = max(3, int(0.47 * cell))
    for j in range(ny):
        for i in range(nx):
            v = int(matrix[j, i])
            if v == 0:
                continue
            c = (margin + i * cell, margin + j * cell)
            if v == 1:
                cv2.circle(img, c, r, (0, 0, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, c, r, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def main(paths: list[str]) -> int:
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    for p in paths:
        img = imread_unicode(p)
        res = recognize_file(p, debug_path=str(out / f"{Path(p).stem}.debug.png"))
        ds = [d for d in res["diagrams"] if "matrix" in d]
        cols = 3 if len(ds) <= 12 else 4
        rows = (len(ds) + cols - 1) // cols
        # 单元尺寸:取各棋图 crop 的最大宽高,保证对齐
        cw = max(d["bbox"][2] for d in ds)
        ch = max(d["bbox"][3] for d in ds)
        label_h = 26
        pair_w = cw * 2 + 12
        cell_h = ch + label_h + 8
        canvas = np.full((rows * cell_h + 8, cols * pair_w + 8, 3), 255, np.uint8)
        for k, d in enumerate(ds):
            x, y, w, h = d["bbox"]
            orig = img[y : y + h, x : x + w]
            nx, ny = d["size"]
            cell = max(10, round(w / nx))
            rec = render_matrix(np.array(d["matrix"], dtype=np.int8), cell)
            rec = cv2.resize(rec, (w, h))
            pair = np.hstack([orig, np.full((h, 12, 3), 200, np.uint8), rec])
            pair = cv2.copyMakeBorder(pair, 0, ch - h, 0, cw * 2 + 12 - pair.shape[1],
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
            r, c = divmod(k, cols)
            y0 = 8 + r * cell_h
            x0 = 8 + c * pair_w
            canvas[y0 + label_h : y0 + label_h + ch, x0 : x0 + pair.shape[1]] = pair
            txt = f"#{d['index']} {nx}x{ny} B{d['black_count']} W{d['white_count']}"
            cv2.putText(canvas, txt, (x0, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
            cv2.putText(canvas, "orig", (x0, y0 + label_h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 120, 0), 1)
            cv2.putText(canvas, "recognized", (x0 + cw + 12, y0 + label_h + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 120, 0), 1)
        dst = out / f"verify_{Path(p).stem}.png"
        imwrite_unicode(str(dst), canvas)
        print(f"{p}: {len(ds)} 图 -> {dst}  ({canvas.shape[1]}x{canvas.shape[0]})")
    return 0


if __name__ == "__main__":
    default = [str(ROOT / "data" / "pages" / f"{p}.jpg") for p in range(1, 11)]
    sys.exit(main(sys.argv[1:] or default))