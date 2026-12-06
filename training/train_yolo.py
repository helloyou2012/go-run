# -*- coding: utf-8 -*-
"""YOLO 方案:合成书页标注训练 YOLOv8n(从头),再映射检测框到格点评估。

实验结论:棋子小而密,检测框互相抑制,该方案明显劣于逐交点 CNN,仅作对照保留。
运行: .venv-torch/bin/python training/train_yolo.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from common import EXPERIMENTS, PAGE_IDS, load_truth, read_page  # noqa: E402
from lib.make_boards import render_book  # noqa: E402

DATA = EXPERIMENTS / "yolo_data"
RUNS = EXPERIMENTS / "runs"


def gen_split(n, seed0, sub):
    d = DATA / sub
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed0)
    for k in range(n):
        nx, ny = int(rng.integers(10, 12)), int(rng.integers(10, 12))
        img, m, cell, margin = render_book(nx, ny, seed=seed0 + k, numbers=bool(k % 3 == 0))
        h, w = img.shape[:2]
        r = 0.47 * cell
        lines = []
        for j in range(ny):
            for i in range(nx):
                v = int(m[j, i])
                if v == 0:
                    continue
                cx, cy = margin + i * cell, margin + j * cell
                x0, x1 = max(0, cx - r), min(w, cx + r)
                y0, y1 = max(0, cy - r), min(h, cy + r)
                if x1 - x0 < 3 or y1 - y0 < 3:
                    continue
                cls = 0 if v == 1 else 1
                lines.append(f"{cls} {((x0+x1)/2)/w:.6f} {((y0+y1)/2)/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
        cv2.imwrite(str(d / "images" / f"{k:04d}.jpg"), img)
        (d / "labels" / f"{k:04d}.txt").write_text("\n".join(lines) + "\n")


def main():
    if DATA.exists():
        shutil.rmtree(DATA)
    print("生成合成 YOLO 数据…")
    gen_split(200, 1000, "train")
    gen_split(40, 5000, "val")
    (DATA / "data.yaml").write_text(
        f"path: {DATA}\ntrain: train/images\nval: val/images\nnames:\n  0: black\n  1: white\n"
    )
    from ultralytics import YOLO

    print("训练 YOLOv8n(从头,CPU)…")
    model = YOLO("yolov8n.yaml")
    model.train(data=str(DATA / "data.yaml"), epochs=100, imgsz=256, batch=16,
                device="cpu", workers=2, project=str(RUNS), name="stones",
                exist_ok=True, verbose=False, plots=False)
    best = RUNS / "stones" / "weights" / "best.pt"
    print("best:", best, best.exists())

    # 评估:真值页上,尺寸已对的图用检测框映射到格点
    model = YOLO(str(best))
    tot = pf = 0
    for p in PAGE_IDS:
        img = read_page(p)
        gt = load_truth(p)
        au = {d["index"]: d for d in gbr.recognize(img)["diagrams"]}
        pp = ps = 0
        for d in gt:
            a = au.get(d["index"])
            if not a or "matrix" not in a:
                continue
            G = np.array(d["matrix"])
            if np.array(a["matrix"]).shape != G.shape:
                continue  # 仅评估尺寸已对(检测本身不负责路数)
            ps += 1
            x, y, w, h = d["bbox"]
            crop = img[y : y + h, x : x + w]
            gx, gy = np.array(a["grid"][0]), np.array(a["grid"][1])
            s = float(np.median(np.diff(gx)))
            M = np.zeros_like(G)
            res = model.predict(crop, imgsz=320, conf=0.25, verbose=False)[0]
            if res.boxes is not None:
                xywh = res.boxes.xywh.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                for (cx, cy, bw, bh), c in zip(xywh, cls):
                    i = int(np.argmin(np.abs(gx - cx)))
                    j = int(np.argmin(np.abs(gy - cy)))
                    if abs(gx[i] - cx) < 0.4 * s and abs(gy[j] - cy) < 0.4 * s:
                        M[j, i] = 1 if c == 0 else 2
            tot += 1
            if np.array_equal(M, G):
                pf += 1
                pp += 1
        print(f"page {p}: size-ok {ps} yolo perfect {pp}")
    print(f"YOLO 总计 {pf}/{tot}")


if __name__ == "__main__":
    main()
