# -*- coding: utf-8 -*-
"""YOLO 域适配:用真值生成真实页标注,微调合成预训练模型,按页留一评估。

运行: .venv-torch/bin/python training/train_yolo_ft.py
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

REAL = EXPERIMENTS / "yolo_real"
RUNS = EXPERIMENTS / "runs"


def build_real():
    if REAL.exists():
        shutil.rmtree(REAL)
    REAL.mkdir()
    index = {}
    for p in PAGE_IDS:
        img = read_page(p)
        gt = load_truth(p)
        au = {d["index"]: d for d in gbr.recognize(img)["diagrams"]}
        for d in gt:
            a = au.get(d["index"])
            if not a or "matrix" not in a:
                continue
            G = np.array(d["matrix"])
            if np.array(a["matrix"]).shape != G.shape:
                continue
            x, y, w, h = d["bbox"]
            crop = img[y : y + h, x : x + w]
            gx, gy = np.array(a["grid"][0]), np.array(a["grid"][1])
            s = float(np.median(np.diff(gx)))
            lines = []
            for j in range(G.shape[0]):
                for i in range(G.shape[1]):
                    v = int(G[j, i])
                    if v == 0:
                        continue
                    if 0 <= gx[i] < w and 0 <= gy[j] < h:
                        r = 0.47 * s
                        x0, x1 = max(0, gx[i] - r), min(w, gx[i] + r)
                        y0, y1 = max(0, gy[j] - r), min(h, gy[j] + r)
                        if x1 - x0 < 3 or y1 - y0 < 3:
                            continue
                        cls = 0 if v == 1 else 1
                        lines.append(f"{cls} {((x0+x1)/2)/w:.6f} {((y0+y1)/2)/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
            name = f"{p}_{d['index']}"
            cv2.imwrite(str(REAL / f"{name}.jpg"), crop)
            (REAL / f"{name}.txt").write_text("\n".join(lines) + "\n")
            index[name] = p
    return index


def write_yaml(train_names, val_names):
    d = REAL / "fold"
    (d / "images" / "train").mkdir(parents=True, exist_ok=True)
    (d / "images" / "val").mkdir(parents=True, exist_ok=True)
    (d / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (d / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for split, names in (("train", train_names), ("val", val_names)):
        for n in names:
            shutil.copy(REAL / f"{n}.jpg", d / "images" / split / f"{n}.jpg")
            shutil.copy(REAL / f"{n}.txt", d / "labels" / split / f"{n}.txt")
    y = d / "data.yaml"
    y.write_text(f"path: {d}\ntrain: images/train\nval: images/val\nnames:\n  0: black\n  1: white\n")
    return y


def eval_page(model, p):
    img = read_page(p)
    gt = load_truth(p)
    au = {d["index"]: d for d in gbr.recognize(img)["diagrams"]}
    tot = pf = 0
    for d in gt:
        a = au.get(d["index"])
        if not a or "matrix" not in a:
            continue
        G = np.array(d["matrix"])
        if np.array(a["matrix"]).shape != G.shape:
            continue
        x, y, w, h = d["bbox"]
        crop = img[y : y + h, x : x + w]
        gx, gy = np.array(a["grid"][0]), np.array(a["grid"][1])
        s = float(np.median(np.diff(gx)))
        M = np.zeros_like(G)
        r = model.predict(crop, imgsz=256, conf=0.3, verbose=False)[0]
        if r.boxes is not None:
            for (cx, cy, bw, bh), c in zip(r.boxes.xywh.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                i = int(np.argmin(np.abs(gx - cx)))
                j = int(np.argmin(np.abs(gy - cy)))
                if abs(gx[i] - cx) < 0.4 * s and abs(gy[j] - cy) < 0.4 * s:
                    M[j, i] = 1 if c == 0 else 2
        tot += 1
        pf += int(np.array_equal(M, G))
    return pf, tot


def main():
    from ultralytics import YOLO

    index = build_real()
    print("真实图", len(index))
    synth_best = RUNS / "stones" / "weights" / "best.pt"
    tot = pf = 0
    for test_p in PAGE_IDS:
        train_names = [n for n, q in index.items() if q != test_p]
        val_names = [n for n, q in index.items() if q == test_p]
        y = write_yaml(train_names + [], val_names)
        model = YOLO(str(synth_best))
        model.train(data=str(y), epochs=15, imgsz=256, batch=16, device="cpu",
                    workers=2, project=str(RUNS), name=f"ft_{test_p}",
                    exist_ok=True, verbose=False, plots=False)
        best = RUNS / f"ft_{test_p}" / "weights" / "best.pt"
        pf_, tot_ = eval_page(YOLO(str(best)), test_p)
        print(f"留一[{test_p}] 全对 {pf_}/{tot_}")
        pf += pf_
        tot += tot_
    print(f"YOLO 域适配总计 {pf}/{tot}")


if __name__ == "__main__":
    main()
