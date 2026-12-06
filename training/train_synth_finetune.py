# -*- coding: utf-8 -*-
"""合成书页预训练 + 10 页真值微调(纯 numpy),输出 models/cnn.npz。

运行: uv run python training/train_synth_finetune.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from cnn_model import CNN, softmax_ce  # noqa: E402
from common import MODELS, build_all_real, build_synth, load_autos  # noqa: E402

PATCH = 16


def train(net, X, Y, epochs, lr, seed=0, augment=True, Xv=None, Yv=None, tag="train"):
    """在已有网络权重上继续训练;有验证集时保留验证集最优权重。"""
    rng = np.random.default_rng(seed)
    n = len(X)
    best = (-1, None)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, 64):
            idx = perm[s : s + 64]
            xb, yb = X[idx].copy(), Y[idx]
            if augment:
                f = rng.random(len(xb)) < 0.5
                xb[f] = xb[f][:, :, ::-1, :]
                f = rng.random(len(xb)) < 0.5
                xb[f] = xb[f][:, :, :, ::-1]
                xb = np.clip(xb * rng.uniform(0.85, 1.15, (len(xb), 1, 1, 1)).astype(np.float32), 0, 1)
            logits = net.forward(xb)
            _, d = softmax_ce(logits, yb)
            net.step(net.backward(d), lr=lr)
        if Xv is not None:
            acc = float((net.forward(Xv).argmax(1) == Yv).mean())
            print(f"  [{tag}] ep{ep+1} val {acc*100:.2f}%")
            if acc > best[0]:
                best = (acc, {k: v.copy() for k, v in net.p.items()})
    if Xv is not None and best[1] is not None:
        for k in net.p:
            net.p[k] = best[1][k]
    return net


def main() -> int:
    gbr._CNN = False
    gbr._MODEL = False
    print("生成合成书页数据…")
    Xs, Ys = build_synth(n_diag=150, per=50, seed=1)
    print("合成:", Xs.shape, "类别分布", np.bincount(Ys, minlength=3).tolist())

    autos = load_autos()
    data = build_all_real(autos)
    Xr_l, Yr_l = zip(*(data[p] for p in data))
    Xr, Yr = np.concatenate(Xr_l), np.concatenate(Yr_l)
    print("真实:", Xr.shape, "类别分布", np.bincount(Yr, minlength=3).tolist())

    net = CNN(in_c=3, size=PATCH, seed=0)
    print("阶段1:合成预训练")
    net = train(net, Xs, Ys, epochs=8, lr=2e-3, seed=2, Xv=Xr, Yv=Yr, tag="synth")
    print("阶段2:真值微调")
    net = train(net, Xr, Yr, epochs=12, lr=5e-4, seed=3, Xv=Xr, Yv=Yr, tag="finetune")
    net.save(MODELS / "cnn.npz")
    print(f"已保存 {MODELS / 'cnn.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
