# -*- coding: utf-8 -*-
"""视觉模型方案:ImageNet 预训练 ResNet18 冻结特征 + 交点分类头。

- 交点 64×64 补丁 → ResNet18(去 fc)512 维特征
- 合成书页预训练分类头 → 10 页真值微调
- 保存 models/vision_head.pt,并在真值上评估整图全对

运行: .venv-torch/bin/python training/train_vision.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from common import MODELS, build_all_real, build_synth, load_autos, load_truth, read_page  # noqa: E402

P = 64
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def patch64(padded: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    half = max(8, int(0.62 * s))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    w = 2 * half + 1
    canvas = np.zeros((w, w, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(padded.shape[1], x0 + w), min(padded.shape[0], y0 + w)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = padded[sy0:sy1, sx0:sx1]
    small = cv2.resize(canvas, (P, P), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
    return ((small - MEAN) / STD).transpose(2, 0, 1)  # CHW,与公共数据加载保持一致


@torch.no_grad()
def feats(backbone, X, bs=128):
    out = []
    for i in range(0, len(X), bs):
        out.append(backbone(torch.from_numpy(X[i : i + bs])).flatten(1))
    return torch.cat(out).numpy()


def classify_vision(backbone, head, view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    nx, ny = len(xs), len(ys)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    rr = int(np.ceil(0.62 * s)) + 1
    v = cv2.copyMakeBorder(view, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
    ps = [patch64(v, xs[i] + rr, ys[j] + rr, s) for j in range(ny) for i in range(nx)]
    X = np.stack(ps)
    with torch.no_grad():
        f = backbone(torch.from_numpy(X)).numpy()
        pred = head(torch.from_numpy(f)).argmax(1).numpy().reshape(ny, nx)
    return pred.astype(np.int8)


def main() -> int:
    gbr._CNN = False
    gbr._MODEL = False
    print("构建数据…")
    Xs, Ys = build_synth(150, 50, seed=1, patch_fn=patch64, pad_frac=0.62)
    autos = load_autos()
    data = build_all_real(autos, patch_fn=patch64, pad_frac=0.62)
    Xr_l, Yr_l = zip(*(data[p] for p in data))
    Xr, Yr = np.concatenate(Xr_l), np.concatenate(Yr_l)
    print("synth", Xs.shape, "real", Xr.shape)

    torch.manual_seed(0)
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone = nn.Sequential(*list(net.children())[:-1], nn.Flatten()).eval()
    for p_ in backbone.parameters():
        p_.requires_grad_(False)

    print("提取特征…")
    Fs, Fr = feats(backbone, Xs), feats(backbone, Xr)
    head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 3))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    ts, ys = torch.from_numpy(Fs), torch.from_numpy(Ys)
    tr, yr = torch.from_numpy(Fr), torch.from_numpy(Yr)

    print("阶段1:合成预训练头")
    for ep in range(60):
        opt.zero_grad()
        loss = lossf(head(ts), ys)
        loss.backward()
        opt.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                acc = float((head(tr).argmax(1).numpy() == Yr).mean())
            print(f"  ep{ep+1} loss {loss.item():.3f} real-val {acc*100:.2f}%")

    print("阶段2:真值微调头")
    for ep in range(120):
        opt.zero_grad()
        loss = lossf(head(tr), yr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((head(tr).argmax(1).numpy() == Yr).mean())
    print(f"真值逐点准确率 {acc*100:.2f}%")
    out = MODELS / "vision_head.pt"
    torch.save({"head": head.state_dict()}, out)

    # 整图评估:用视觉模型替换分类器
    gbr.classify_with_cnn = lambda view, xs, ys: classify_vision(backbone, head, view, xs, ys)
    tot = pf = 0
    for p in autos:
        img = read_page(p)
        gt = load_truth(p)
        au = {d["index"]: d for d in gbr.recognize(img)["diagrams"]}
        pp = 0
        for d in gt:
            a = au.get(d["index"])
            G = np.array(d["matrix"])
            tot += 1
            if a and "matrix" in a and np.array_equal(np.array(a["matrix"]), G):
                pf += 1
                pp += 1
        print(f"page {p}: 视觉模型全对 {pp}/{len(gt)}")
    print(f"视觉模型总计 {pf}/{tot}")
    print(f"已保存 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
