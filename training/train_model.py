# -*- coding: utf-8 -*-
"""用 10 页 / 168 图人工真值训练轻量岭回归交点分类器(空/黑/白,纯 numpy)。

- 特征:交叉点邻域 BGR+灰度缩略图与少量统计(与推理共用 ``stone_patch_feat``)
- 模型:对 one-hot 标签的岭回归,取 argmax
- 评估:按页留一交叉验证,如实报告逐点准确率
- 输出:models/model.npz

该方案仅作对照保留;当前默认分类器为小 CNN。
运行: uv run python training/train_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from common import MODELS, build_all_real, load_autos  # noqa: E402


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    onehot = np.eye(3)[Y]
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ onehot)
    b = onehot.mean(0) - Xs.mean(0) @ W
    return W, b, mu, sd


def ridge_pred(X, W, b, mu, sd):
    return np.argmax((X - mu) / sd @ W + b, axis=1)


def main() -> int:
    gbr._CNN = False
    gbr._MODEL = False
    autos = load_autos()
    data = build_all_real(autos, patch_fn=gbr.stone_patch_feat)

    tot = corr = 0
    for test_p in data:
        Xtr = np.concatenate([data[q][0] for q in data if q != test_p])
        Ytr = np.concatenate([data[q][1] for q in data if q != test_p])
        Xte, Yte = data[test_p]
        W, b, mu, sd = ridge_fit(Xtr, Ytr)
        pred = ridge_pred(Xte, W, b, mu, sd)
        acc = float(np.mean(pred == Yte))
        cm = np.zeros((3, 3), np.int64)
        for t, q in zip(Yte, pred):
            cm[t, q] += 1
        print(f"留一[{test_p}]: 准确率 {acc*100:.2f}%  混淆(行=真,列=预测):\n{cm}")
        tot += len(Yte)
        corr += int(np.sum(pred == Yte))
    print(f"留一总计: {corr}/{tot} = {corr/tot*100:.2f}%")

    X = np.concatenate([data[p][0] for p in data])
    Y = np.concatenate([data[p][1] for p in data])
    W, b, mu, sd = ridge_fit(X, Y)
    np.savez(MODELS / "model.npz", W=W, b=b, mu=mu, sd=sd)
    print(f"模型已保存: {MODELS / 'model.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
