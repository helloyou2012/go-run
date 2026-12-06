# -*- coding: utf-8 -*-
"""纯 numpy 小型 CNN(conv-relu-pool ×2 → fc → softmax),含 im2col 反向传播与 Adam。

输入: N×3×H×W (BGR, [0,1]);输出: N×3 logits(空/黑/白)。
"""
from __future__ import annotations

import numpy as np


def _im2col(x: np.ndarray, kh: int, kw: int, pad: int, stride: int) -> tuple[np.ndarray, int, int]:
    n, c, h, w = x.shape
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ho = (h + 2 * pad - kh) // stride + 1
    wo = (w + 2 * pad - kw) // stride + 1
    cols = np.empty((n, c, kh, kw, ho, wo), dtype=x.dtype)
    for yy in range(kh):
        for xx in range(kw):
            cols[:, :, yy, xx, :, :] = x[:, :, yy : yy + ho * stride : stride, xx : xx + wo * stride : stride]
    return cols.reshape(n, c * kh * kw, ho * wo), ho, wo


def _col2im(cols: np.ndarray, x_shape, kh: int, kw: int, pad: int, stride: int, ho: int, wo: int) -> np.ndarray:
    n, c, h, w = x_shape
    cols = cols.reshape(n, c, kh, kw, ho, wo)
    out = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for yy in range(kh):
        for xx in range(kw):
            out[:, :, yy : yy + ho * stride : stride, xx : xx + wo * stride : stride] += cols[:, :, yy, xx, :, :]
    if pad:
        out = out[:, :, pad:-pad, pad:-pad]
    return out


class CNN:
    def __init__(self, in_c: int = 3, size: int = 16, seed: int = 0, c1: int = 8, c2: int = 16, fc: int = 64):
        rng = np.random.default_rng(seed)
        self.c1, self.c2 = c1, c2
        self.p = {}
        self.p["W1"] = rng.normal(0, np.sqrt(2.0 / (in_c * 9)), (c1, in_c * 9)).astype(np.float32)
        self.p["b1"] = np.zeros(c1, np.float32)
        self.p["W2"] = rng.normal(0, np.sqrt(2.0 / (c1 * 9)), (c2, c1 * 9)).astype(np.float32)
        self.p["b2"] = np.zeros(c2, np.float32)
        flat = c2 * (size // 4) * (size // 4)
        self.p["W3"] = rng.normal(0, np.sqrt(2.0 / flat), (fc, flat)).astype(np.float32)
        self.p["b3"] = np.zeros(fc, np.float32)
        self.p["W4"] = rng.normal(0, np.sqrt(2.0 / fc), (3, fc)).astype(np.float32)
        self.p["b4"] = np.zeros(3, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        cols1, ho, wo = _im2col(x, 3, 3, 1, 1)
        z1 = np.einsum("oc,ncp->nop", self.p["W1"], cols1) + self.p["b1"][None, :, None]
        z1 = z1.reshape(n, self.c1, ho, wo)
        a1 = np.maximum(z1, 0)
        p1, idx1 = self._pool(a1)
        cols2, ho2, wo2 = _im2col(p1, 3, 3, 1, 1)
        z2 = np.einsum("oc,ncp->nop", self.p["W2"], cols2) + self.p["b2"][None, :, None]
        z2 = z2.reshape(n, self.c2, ho2, wo2)
        a2 = np.maximum(z2, 0)
        p2, idx2 = self._pool(a2)
        f = p2.reshape(n, -1)
        z3 = f @ self.p["W3"].T + self.p["b3"]
        a3 = np.maximum(z3, 0)
        logits = a3 @ self.p["W4"].T + self.p["b4"]
        self.cache = (x, cols1, z1, a1, idx1, p1.shape, cols2, z2, a2, idx2, p2.shape, f, z3, a3)
        return logits

    @staticmethod
    def _pool(a: np.ndarray):
        n, c, h, w = a.shape
        h2, w2 = h // 2, w // 2
        a4 = a[:, :, : h2 * 2, : w2 * 2].reshape(n, c, h2, 2, w2, 2)
        idx = a4.reshape(n, c, h2, w2, 4).argmax(-1)
        out = a4.max(axis=(3, 5))
        return out, idx

    @staticmethod
    def _unpool(dout: np.ndarray, idx: np.ndarray, shape):
        n, c, h, w = shape
        h2, w2 = h // 2, w // 2
        d = np.zeros((n, c, h2, w2, 4), dtype=dout.dtype)
        np.put_along_axis(d, idx[..., None], dout[..., None], axis=-1)
        return d.reshape(n, c, h2, 2, w2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h2 * 2, w2 * 2)

    def backward(self, dlogits: np.ndarray):
        x, cols1, z1, a1, idx1, p1shape, cols2, z2, a2, idx2, p2shape, f, z3, a3 = self.cache
        n = x.shape[0]
        g = {}
        g["W4"] = dlogits.T @ a3
        g["b4"] = dlogits.sum(0)
        da3 = dlogits @ self.p["W4"]
        dz3 = da3 * (z3 > 0)
        g["W3"] = dz3.T @ f
        g["b3"] = dz3.sum(0)
        df = dz3 @ self.p["W3"]
        dp2 = df.reshape(p2shape)
        da2 = self._unpool(dp2, idx2, (n, self.c2, a2.shape[2], a2.shape[3]))
        dz2 = da2 * (z2 > 0)
        dz2f = dz2.reshape(n, self.c2, -1)
        g["W2"] = np.einsum("nop,nkp->ok", dz2f, cols2)
        g["b2"] = dz2.sum((0, 2, 3))
        dcols2 = np.einsum("oc,noq->ncq", self.p["W2"], dz2f)
        ho2, wo2 = z2.shape[2], z2.shape[3]
        dp1 = _col2im(dcols2, (n, self.c1, p1shape[2], p1shape[3]), 3, 3, 1, 1, ho2, wo2)
        da1 = self._unpool(dp1, idx1, (n, self.c1, a1.shape[2], a1.shape[3]))
        dz1 = da1 * (z1 > 0)
        dz1f = dz1.reshape(n, self.c1, -1)
        g["W1"] = np.einsum("nop,nkp->ok", dz1f, cols1)
        g["b1"] = dz1.sum((0, 2, 3))
        return g

    def step(self, g: dict, lr: float = 1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g[k]
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g[k] ** 2)
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    def save(self, path):
        np.savez(path, **self.p)

    def load(self, path):
        d = np.load(path)
        for k in self.p:
            self.p[k] = d[k].astype(np.float32)
        return self


def softmax_ce(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    loss = float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean())
    d = p.copy()
    d[np.arange(len(y)), y] -= 1
    return loss, d / len(y)


def train_cnn(X, Y, Xv, Yv, epochs=40, bs=64, lr=1e-3, seed=0, size=16, augment=True, verbose=True):
    rng = np.random.default_rng(seed)
    net = CNN(in_c=X.shape[1], size=size, seed=seed)
    n = len(X)
    best = (-1, None)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb, yb = X[idx].copy(), Y[idx]
            if augment:
                flip = rng.random(len(xb)) < 0.5
                xb[flip] = xb[flip][:, :, ::-1, :]
                flip2 = rng.random(len(xb)) < 0.5
                xb[flip2] = xb[flip2][:, :, :, ::-1]
                xb = np.clip(xb * rng.uniform(0.85, 1.15, (len(xb), 1, 1, 1)).astype(np.float32), 0, 1)
            logits = net.forward(xb)
            loss, d = softmax_ce(logits, yb)
            net.step(net.backward(d), lr=lr)
            tot += loss * len(idx)
        acc = float((net.forward(Xv).argmax(1) == Yv).mean())
        if acc > best[0]:
            best = (acc, {k: v.copy() for k, v in net.p.items()})
        if verbose:
            print(f"  epoch {ep+1:2d} loss {tot/n:.3f} val {acc*100:.2f}%")
    for k in net.p:
        net.p[k] = best[1][k]
    return net, best[0]