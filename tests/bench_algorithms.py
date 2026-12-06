# -*- coding: utf-8 -*-
"""统一口径对比所有识别方案:流水线级 + 分类器级。

流水线级:分别启用 小CNN / 环形阈值 / 岭回归 三条完整流水线,统计整图全对与逐点准确率。
分类器级:固定默认自动网格,单独比较各分类器与融合规则;有 torch 时附带 ResNet18 与 YOLO。

运行:
    uv run python tests/bench_algorithms.py                 # 纯 numpy 方案
    .venv-torch/bin/python tests/bench_algorithms.py        # 追加 ResNet18 / 融合 / YOLO

说明:
- 10 页共 168 张棋图;分类器级统计以默认流水线尺寸判对的棋图为分母。
- 所有方案共用同一自动网格,因此路数错误无法靠换分类器修复。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import go_board_recognizer as gbr  # noqa: E402
from common import EXPERIMENTS, MODELS, PAGE_IDS, load_truth, read_page  # noqa: E402

TOTAL = 0


class Stat:
    def __init__(self):
        self.n = self.perfect = self.err = self.pts = 0

    def add(self, pred: np.ndarray, gt: np.ndarray) -> None:
        self.n += 1
        self.pts += gt.size
        self.err += int(np.count_nonzero(pred != gt))
        self.perfect += int(np.array_equal(pred, gt))

    def merge(self, other: "Stat") -> None:
        self.n += other.n
        self.pts += other.pts
        self.err += other.err
        self.perfect += other.perfect

    @property
    def acc(self) -> float:
        return 1.0 - self.err / self.pts if self.pts else 0.0


def score_diagrams(diagrams: dict[int, dict], truth: list[dict]) -> Stat:
    st = Stat()
    for d in truth:
        a = diagrams.get(d["index"])
        if not a or "matrix" not in a:
            continue
        G = np.array(d["matrix"])
        A = np.array(a["matrix"])
        if A.shape != G.shape:
            continue
        st.add(A, G)
    return st


def run_pipeline(imgs: dict[str, np.ndarray], mode: str) -> tuple[dict[str, dict], float]:
    """按分类器配置跑完整流水线,返回 ({页: 结果}, 耗时)。"""
    os.environ.pop("GO_USE_MODEL", None)
    os.environ.pop("GO_NO_CNN", None)
    if mode == "cnn":
        gbr._CNN, gbr._MODEL = None, False
    elif mode == "ring":
        gbr._CNN, gbr._MODEL = False, False
    elif mode == "ridge":
        gbr._CNN, gbr._MODEL = False, None
        os.environ["GO_USE_MODEL"] = "1"
    else:
        raise ValueError(mode)
    t0 = time.time()
    out = {p: gbr.recognize(img) for p, img in imgs.items()}
    dt = time.time() - t0
    os.environ.pop("GO_USE_MODEL", None)
    return out, dt


def pipeline_view(img: np.ndarray, bbox, gx, gy):
    """按推理流水线的方式裁出带边距的分类视图。"""
    x, y, w, h = bbox
    ax, ay = x + np.asarray(gx), y + np.asarray(gy)
    s = (float(np.median(np.diff(ax))) + float(np.median(np.diff(ay)))) / 2
    rr = int(np.ceil(0.6 * s)) + 2
    vx0, vy0 = max(0, int(np.floor(ax[0])) - rr), max(0, int(np.floor(ay[0])) - rr)
    vx1 = min(img.shape[1], int(np.ceil(ax[-1])) + rr + 1)
    vy1 = min(img.shape[0], int(np.ceil(ay[-1])) + rr + 1)
    return img[vy0:vy1, vx0:vx1], ax - vx0, ay - vy0


def load_vision():
    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
        from train_vision import classify_vision
    except Exception as e:  # torch 环境不可用
        print(f"- 跳过 ResNet18: {e}")
        return None
    from torch import nn

    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone = nn.Sequential(*list(net.children())[:-1], nn.Flatten()).eval()
    for p_ in backbone.parameters():
        p_.requires_grad_(False)
    head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 3))
    head.load_state_dict(torch.load(MODELS / "vision_head.pt")["head"])
    head.eval()
    return lambda view, xs, ys: classify_vision(backbone, head, view, xs, ys)


def load_yolo():
    try:
        from ultralytics import YOLO
    except Exception as e:
        print(f"- 跳过 YOLO: {e}")
        return None
    paths = {p: EXPERIMENTS / "runs" / f"ft_{p}" / "weights" / "best.pt" for p in PAGE_IDS}
    if not all(p.exists() for p in paths.values()):
        print("- 跳过 YOLO: 缺少 experiments/runs/ft_*/weights/best.pt")
        return None
    return {p: YOLO(str(path)) for p, path in paths.items()}


def yolo_matrix(model, img: np.ndarray, bbox, gx, gy) -> np.ndarray:
    x, y, w, h = bbox
    crop = img[y : y + h, x : x + w]
    gx, gy = np.asarray(gx), np.asarray(gy)
    s = float(np.median(np.diff(gx)))
    M = np.zeros((len(gy), len(gx)), np.int8)
    r = model.predict(crop, imgsz=256, conf=0.3, verbose=False)[0]
    if r.boxes is not None:
        for (cx, cy, bw, bh), c in zip(r.boxes.xywh.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            i = int(np.argmin(np.abs(gx - cx)))
            j = int(np.argmin(np.abs(gy - cy)))
            if abs(gx[i] - cx) < 0.4 * s and abs(gy[j] - cy) < 0.4 * s:
                M[j, i] = 1 if c == 0 else 2
    return M


def print_table(title: str, rows: list[tuple[str, Stat, str]]) -> None:
    print(f"\n{title}")
    print(f"{'方案':<22}{f'整图全对/{TOTAL}':>12}{'逐点准确率':>12}{'备注':>18}")
    print("-" * 64)
    for name, st, note in rows:
        print(f"{name:<22}{st.perfect:>6}/{TOTAL:<2}{st.acc*100:>11.2f}%{note:>18}")


def main() -> int:
    global TOTAL
    imgs = {p: read_page(p) for p in PAGE_IDS}
    truths = {p: load_truth(p) for p in PAGE_IDS}
    TOTAL = sum(len(t) for t in truths.values())

    # ---- 流水线级 ----
    variants = [("小CNN(默认)", "cnn"), ("环形阈值", "ring"), ("岭回归", "ridge")]
    pipe_stats = []
    default_results = None
    for label, mode in variants:
        results, seconds = run_pipeline(imgs, mode)
        st = Stat()
        for p, truth in truths.items():
            diags = {d["index"]: d for d in results[p]["diagrams"]}
            st.merge(score_diagrams(diags, truth))
        if mode == "cnn":
            default_results = results
        pipe_stats.append((label, st, f"{seconds:.1f}s"))
        print(f"- 已跑 {label}: 整图全对 {st.perfect}/{st.n}, 逐点 {st.acc*100:.2f}%, {seconds:.1f}s")

    size_ok = 0
    for p, truth in truths.items():
        diags = {d["index"]: d for d in default_results[p]["diagrams"]}
        for d in truth:
            a = diags.get(d["index"])
            if a and "matrix" in a and np.array(a["matrix"]).shape == np.array(d["matrix"]).shape:
                size_ok += 1
    print_table(f"== 流水线级(完整识别;默认尺寸判对 {size_ok}/{TOTAL}) ==", pipe_stats)

    # ---- 分类器级(固定默认网格) ----
    vision = load_vision()
    yolo = load_yolo()
    stats = {
        "A(默认小CNN)": Stat(),
        "D(对角线)": Stat(),
        "R(环形阈值)": Stat(),
        "V(ResNet18)": Stat(),
        "vote3(A,D,V)": Stat(),
        "YOLO(留一)": Stat(),
    }
    t = {k: 0.0 for k in stats}
    t["A(默认小CNN)"] = 0.0  # 已包含在流水线计时中

    for p, truth in truths.items():
        img = imgs[p]
        diags = {d["index"]: d for d in default_results[p]["diagrams"]}
        for d in truth:
            a = diags.get(d["index"])
            if not a or "matrix" not in a:
                continue
            G = np.array(d["matrix"])
            A = np.array(a["matrix"])
            if A.shape != G.shape:
                continue
            view, xs, ys = pipeline_view(img, d["bbox"], a["grid"][0], a["grid"][1])

            t0 = time.time()
            D = gbr.classify_diag(view, xs, ys)
            t["D(对角线)"] += time.time() - t0

            t0 = time.time()
            R = gbr.classify_stones(view, xs, ys)
            t["R(环形阈值)"] += time.time() - t0

            stats["A(默认小CNN)"].add(A, G)
            stats["D(对角线)"].add(D, G)
            stats["R(环形阈值)"].add(R, G)

            if vision is not None:
                t0 = time.time()
                V = vision(view, xs, ys)
                t["V(ResNet18)"] += time.time() - t0
                stats["V(ResNet18)"].add(V, G)
                vote3 = np.where((A == V) | (A == D), A, np.where(V == D, V, A))
                stats["vote3(A,D,V)"].add(vote3, G)
            if yolo is not None:
                t0 = time.time()
                Y = yolo_matrix(yolo[p], img, d["bbox"], a["grid"][0], a["grid"][1])
                t["YOLO(留一)"] += time.time() - t0
                stats["YOLO(留一)"].add(Y, G)

    rows = []
    for name, st in stats.items():
        if st.n == 0:
            continue
        note = "-" if name == "A(默认小CNN)" else f"{t[name]:.1f}s/{st.n}图"
        rows.append((name, st, note))
    n_eval = stats["A(默认小CNN)"].n
    print_table(f"== 分类器级(固定自动网格;评尺寸判对的 {n_eval} 张,全对按 {TOTAL} 计) ==", rows)

    # ---- 路数错误清单 ----
    bad = []
    for p, truth in truths.items():
        diags = {d["index"]: d for d in default_results[p]["diagrams"]}
        for d in truth:
            a = diags.get(d["index"])
            G = np.array(d["matrix"])
            if not a or "matrix" not in a:
                bad.append(f"{p}#{d['index']}: 缺失")
            elif np.array(a["matrix"]).shape != G.shape:
                bad.append(f"{p}#{d['index']}: {np.array(a['matrix']).shape} != {G.shape}")
    print(f"\n路数错误 {len(bad)} 张(所有分类器共用网格,无法靠分类器修复):")
    for b in bad:
        print("  " + b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
