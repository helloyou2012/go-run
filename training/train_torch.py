# -*- coding: utf-8 -*-
"""PyTorch 训练交点 CNN(架构与 numpy 推理一致),导出 models/cnn.npz。

流程:合成书页预训练 → 10 页真值微调 → numpy/torch 前向一致性校验 → 保存权重。
运行(需 torch 环境): .venv-torch/bin/python training/train_torch.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from common import MODELS, build_all_real, build_synth, load_autos  # noqa: E402

PATCH = 16


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.c2(x))
        x = torch.max_pool2d(x, 2)
        x = x.flatten(1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def to_t(X):
    return torch.from_numpy(X)


def augment_np(X, Y, rng):
    X = X.copy()
    f = rng.random(len(X)) < 0.5
    X[f] = X[f][:, :, ::-1, :]
    f = rng.random(len(X)) < 0.5
    X[f] = X[f][:, :, :, ::-1]
    X = np.clip(X * rng.uniform(0.85, 1.15, (len(X), 1, 1, 1)).astype(np.float32), 0, 1)
    return X, Y


def fit(net, X, Y, Xv, Yv, epochs, lr, seed=0, augment=True, tag=""):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    n = len(X)
    best = (-1.0, None)
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, 64):
            idx = perm[s : s + 64]
            xb, yb = X[idx], Y[idx]
            if augment:
                xb, yb = augment_np(xb, yb, rng)
            opt.zero_grad()
            loss = lossf(net(to_t(xb)), torch.from_numpy(yb))
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = float((net(to_t(Xv)).argmax(1).numpy() == Yv).mean())
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in net.state_dict().items()})
        print(f"  [{tag}] ep{ep+1} val {acc*100:.2f}%")
    net.load_state_dict(best[1])
    return net


def export_npz(net, X_check):
    """导出到 numpy 推理格式,并做前向一致性校验。"""
    import cnn_model

    sd = net.state_dict()
    out = MODELS / "cnn.npz"
    np.savez(
        out,
        W1=sd["c1.weight"].reshape(8, -1).numpy().astype(np.float32),
        b1=sd["c1.bias"].numpy().astype(np.float32),
        W2=sd["c2.weight"].reshape(16, -1).numpy().astype(np.float32),
        b2=sd["c2.bias"].numpy().astype(np.float32),
        W3=sd["fc1.weight"].numpy().astype(np.float32),
        b3=sd["fc1.bias"].numpy().astype(np.float32),
        W4=sd["fc2.weight"].numpy().astype(np.float32),
        b4=sd["fc2.bias"].numpy().astype(np.float32),
    )
    net_np = cnn_model.CNN(in_c=3, size=PATCH)
    net_np.load(str(out))
    with torch.no_grad():
        lt = net(to_t(X_check[:64])).numpy()
    ln = net_np.forward(X_check[:64])
    err = float(np.abs(lt - ln).max())
    agree = float((lt.argmax(1) == ln.argmax(1)).mean())
    print(f"numpy/torch 一致性: max|Δlogit|={err:.4f}  argmax一致 {agree*100:.1f}%")
    print(f"已保存 {out}")


def main():
    gbr._CNN = False
    gbr._MODEL = False
    print("构建合成数据…")
    Xs, Ys = build_synth(150, 50, seed=1)
    print("合成:", Xs.shape, np.bincount(Ys, minlength=3).tolist())

    autos = load_autos()
    data = build_all_real(autos)
    Xr, Yr = np.concatenate([data[p][0] for p in data]), np.concatenate([data[p][1] for p in data])
    print("真实:", Xr.shape, np.bincount(Yr, minlength=3).tolist())

    torch.manual_seed(0)
    net = Net()
    print("阶段1:合成预训练")
    fit(net, Xs, Ys, Xr, Yr, epochs=10, lr=2e-3, seed=2, tag="synth")
    print("阶段2:真值微调")
    fit(net, Xr, Yr, Xr, Yr, epochs=15, lr=5e-4, seed=3, tag="finetune")
    export_npz(net, Xr)


if __name__ == "__main__":
    main()
