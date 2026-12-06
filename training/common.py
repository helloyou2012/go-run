# -*- coding: utf-8 -*-
"""训练脚本共享工具:目录常量、真值读取、样本提取与合成数据生成。

所有训练脚本都从这里获取路径和数据集,避免各自硬编码 ``1.jpg`` /
``cnn.npz`` 等位置;补丁提取逻辑也只保留这一份。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
PAGES = DATA / "pages"
TRUTH = DATA / "truth"
MODELS = ROOT / "models"
EXPERIMENTS = ROOT / "experiments"
PAGE_IDS = tuple(str(i) for i in range(1, 11))

from lib.make_boards import render_book  # noqa: E402


def page_path(p: str) -> Path:
    return PAGES / f"{p}.jpg"


def truth_path(p: str) -> Path:
    return TRUTH / f"{p}_corrected.json"


def load_truth(p: str) -> list[dict]:
    return json.loads(truth_path(p).read_text(encoding="utf-8"))["diagrams"]


def read_page(p: str) -> np.ndarray:
    import go_board_recognizer as gbr

    return gbr.imread_unicode(str(page_path(p)))


def load_autos(ids=PAGE_IDS) -> dict[str, dict]:
    """对每页跑一遍识别,返回 {页号: 识别结果}(提供自动格点)。"""
    import go_board_recognizer as gbr

    return {p: gbr.recognize(read_page(p)) for p in ids}


def patch16(padded: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    """16×16 BGR 补丁(小 CNN 输入),调用方需先对补丁视图补边。"""
    half = max(6, int(0.55 * s))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    ww = 2 * half + 1
    canvas = np.zeros((ww, ww, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(padded.shape[1], x0 + ww), min(padded.shape[0], y0 + ww)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = padded[sy0:sy1, sx0:sx1]
    small = cv2.resize(canvas, (16, 16), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).transpose(2, 0, 1) / 255.0


def build_synth(n_diag: int = 150, per: int = 50, seed: int = 0,
                patch_fn=patch16, pad_frac: float = 0.55):
    """渲染合成棋书页并采样交点补丁,返回 (X, Y)。"""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for d in range(n_diag):
        nx, ny = int(rng.integers(10, 12)), int(rng.integers(10, 12))
        img, m, cell, margin = render_book(nx, ny, seed=d, numbers=bool(d % 3 == 0))
        rr = int(np.ceil(pad_frac * cell)) + 1
        padded = cv2.copyMakeBorder(img, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
        cells = [(j, i) for j in range(ny) for i in range(nx)]
        sel = cells if len(cells) <= per else [cells[k] for k in rng.choice(len(cells), per, replace=False)]
        for j, i in sel:
            X.append(patch_fn(padded, margin + i * cell + rr, margin + j * cell + rr, cell))
            Y.append(int(m[j, i]))
    return np.array(X, np.float32), np.array(Y, np.int64)


def build_real(p: str, auto: dict, patch_fn=patch16, pad_frac: float = 0.55):
    """用人工真值 + 自动格点提取单页样本,只保留尺寸已对齐的棋图。"""
    img = read_page(p)
    gt = load_truth(p)
    amap = {d["index"]: d for d in auto["diagrams"]}
    X, Y = [], []
    for d in gt:
        a = amap.get(d["index"])
        if not a or "matrix" not in a or "grid" not in a:
            continue
        G = np.array(d["matrix"])
        if G.shape != (d["size"][1], d["size"][0]) or G.shape != np.array(a["matrix"]).shape:
            continue  # 只用尺寸已对齐的图,保证格点↔标签一致
        x, y, w, h = d["bbox"]
        crop = img[y : y + h, x : x + w]
        gx = np.asarray(a["grid"][0], dtype=np.float64)
        gy = np.asarray(a["grid"][1], dtype=np.float64)
        s = float(np.median(np.diff(gx)))
        rr = int(np.ceil(pad_frac * s)) + 1
        padded = cv2.copyMakeBorder(crop, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
        nx, ny = d["size"]
        for j in range(ny):
            for i in range(nx):
                if not (-0.5 * s <= gx[i] <= w + 0.5 * s and -0.5 * s <= gy[j] <= h + 0.5 * s):
                    continue
                X.append(patch_fn(padded, gx[i] + rr, gy[j] + rr, s))
                Y.append(int(G[j, i]))
    return np.array(X, np.float32), np.array(Y, np.int64)


def build_all_real(autos: dict[str, dict], patch_fn=patch16, pad_frac: float = 0.55):
    """返回 {页号: (X, Y)},并打印每页交点数。"""
    data = {}
    for p, auto in autos.items():
        data[p] = build_real(p, auto, patch_fn=patch_fn, pad_frac=pad_frac)
        print(f"page {p}: {len(data[p][1])} 交点")
    return data
