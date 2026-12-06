# -*- coding: utf-8 -*-
"""用 10 页 / 168 图真值训练小型 CNN 交点分类器(纯 numpy),按页留一评估。

输出: models/cnn.npz
运行: uv run python training/train_cnn.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import go_board_recognizer as gbr  # noqa: E402
from cnn_model import train_cnn  # noqa: E402
from common import MODELS, build_all_real, load_autos  # noqa: E402


def main() -> int:
    gbr._CNN = False  # 取格点时禁用已有模型,保证对齐用环带法
    gbr._MODEL = False
    autos = load_autos()
    data = build_all_real(autos)

    corr = tot = 0
    for test_p in data:
        Xtr = np.concatenate([data[q][0] for q in data if q != test_p])
        Ytr = np.concatenate([data[q][1] for q in data if q != test_p])
        Xte, Yte = data[test_p]
        net, _ = train_cnn(Xtr, Ytr, Xte, Yte, epochs=12, seed=1, verbose=False)
        pred = net.forward(Xte).argmax(1)
        acc = float(np.mean(pred == Yte))
        cm = np.zeros((3, 3), np.int64)
        for t, q in zip(Yte, pred):
            cm[t, q] += 1
        print(f"留一[{test_p}]: {acc*100:.2f}% 混淆:\n{cm}")
        corr += int(np.sum(pred == Yte))
        tot += len(Yte)
    print(f"留一总计: {corr}/{tot} = {corr/tot*100:.2f}%")

    X = np.concatenate([data[p][0] for p in data])
    Y = np.concatenate([data[p][1] for p in data])
    net, acc = train_cnn(X, Y, X, Y, epochs=25, seed=0, verbose=True)
    net.save(MODELS / "cnn.npz")
    print(f"CNN 已保存: {MODELS / 'cnn.npz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
