# -*- coding: utf-8 -*-
"""合成棋盘图片生成器:用于验证识别算法(木质盘面 / 浅色数字盘面 / 照片透视模拟)。"""
from __future__ import annotations

import cv2
import numpy as np

STAR_POINTS = {19: [3, 9, 15], 13: [3, 6, 9], 9: [2, 4, 6]}


def random_matrix(n: int, count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = np.zeros((n, n), dtype=np.int8)
    idx = rng.choice(n * n, size=min(count, n * n), replace=False)
    for k, p in enumerate(idx):
        m[p // n, p % n] = 1 if k % 2 == 0 else 2
    return m


def _stone_patch(r: int, black: bool, rng: np.random.Generator):
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    d = np.sqrt(xx * xx + yy * yy) / r
    base = 38.0 if black else 232.0
    light = np.clip(1 - np.sqrt((xx + 0.35 * r) ** 2 + (yy + 0.4 * r) ** 2) / (1.5 * r), 0, 1)
    v = base + (55 if black else 22) * light**1.5
    v -= (18 if black else 30) * np.clip((d - 0.75) / 0.25, 0, 1)
    patch = np.repeat(v[..., None], 3, axis=2) + rng.normal(0, 2, (2 * r + 1, 2 * r + 1, 3))
    return np.clip(patch, 0, 255), d <= 1.0


def render_board(
    n: int = 19,
    matrix: np.ndarray | None = None,
    style: str = "wood",
    cell: int = 46,
    margin: int = 40,
    numbers: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """渲染一张棋盘图,返回 (BGR图片, 真值矩阵)。style: wood | white"""
    rng = np.random.default_rng(seed)
    size = (n - 1) * cell + 2 * margin
    if matrix is None:
        matrix = random_matrix(n, n * n // 4, seed)

    if style == "wood":
        img = np.full((size, size, 3), (125.0, 185.0, 228.0))  # BGR 木色
        img += rng.normal(0, 4, img.shape)
        grain = np.sin(np.arange(size)[None, :] / 6.5 + rng.uniform(0, 6)) * 7
        img += grain[..., None] * np.array([0.6, 0.8, 1.0])
        line = (45, 55, 70)
    else:
        img = np.full((size, size, 3), 245.0) + rng.normal(0, 1.5, (size, size, 3))
        line = (60, 60, 60)
    img = np.clip(img, 0, 255).astype(np.uint8)

    for k in range(n):
        p = margin + k * cell
        cv2.line(img, (margin, p), (size - margin - 1, p), line, 2)
        cv2.line(img, (p, margin), (p, size - margin - 1), line, 2)
    cv2.rectangle(img, (margin, margin), (size - margin - 1, size - margin - 1), line, 3)
    for a in STAR_POINTS[n]:
        for b in STAR_POINTS[n]:
            cv2.circle(img, (margin + a * cell, margin + b * cell), max(3, cell // 12), line, -1)

    r = int(cell * 0.47)
    move = 0
    for j in range(n):
        for i in range(n):
            v = int(matrix[j, i])
            if v == 0:
                continue
            cx, cy = margin + i * cell, margin + j * cell
            # 投影阴影
            overlay = img.copy()
            cv2.circle(overlay, (cx + 3, cy + 4), r, (50, 50, 50), -1)
            cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
            patch, mask = _stone_patch(r, v == 1, rng)
            x0, y0 = cx - r, cy - r
            region = img[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1]
            region[mask] = patch[mask].astype(np.uint8)
            if style == "white":
                cv2.circle(img, (cx, cy), r, (95, 95, 95), 1)
            if numbers:
                move += 1
                txt = str(move)
                fs = cell / 46 * 0.55
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
                color = (235, 235, 235) if v == 1 else (25, 25, 25)
                cv2.putText(img, txt, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2, cv2.LINE_AA)
    return img, matrix


def simulate_photo(img: np.ndarray, seed: int = 0, rotate: float = 0.0) -> np.ndarray:
    """把渲染图变成"手机照片":透视 + 旋转 + 光照渐变 + 模糊 + 噪声 + JPEG。"""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    pad = 90
    ch, cw = h + 2 * pad, w + 2 * pad
    canvas = np.full((ch, cw, 3), (85.0, 95.0, 105.0))  # 桌面
    canvas += rng.normal(0, 5, canvas.shape)

    jit = lambda: float(rng.uniform(-22, 22))
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = np.array(
        [[pad + jit(), pad + jit()],
         [w + pad + jit(), pad + jit()],
         [w + pad + jit(), h + pad + jit()],
         [pad + jit(), h + pad + jit()]], np.float32)
    if rotate:
        c = dst.mean(axis=0)
        th = np.deg2rad(rotate)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        dst = ((dst - c) @ rot.T + c).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, m, (cw, ch))
    mask = cv2.warpPerspective(np.ones((h, w), np.uint8), m, (cw, ch)) > 0
    canvas = canvas.astype(np.float32)
    canvas[mask] = warped[mask]

    gy = np.linspace(0.72, 1.12, ch)[:, None]
    gx = np.linspace(0.88, 1.08, cw)[None, :]
    canvas *= (gy * gx)[..., None]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 3, canvas.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def render_book(
    nx: int = 11,
    ny: int = 11,
    matrix: np.ndarray | None = None,
    cell: int | None = None,
    seed: int = 0,
    numbers: bool = False,
    jpeg: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """渲染棋书扫描页风格:白底、浅细线、黑实心子、白子淡描边、可跨线。

    返回 (BGR图, 真值矩阵, 格距 cell, 边距 margin)。
    """
    rng = np.random.default_rng(seed)
    if matrix is None:
        p = rng.uniform(0.25, 0.55)
        matrix = (rng.random((ny, nx)) < p).astype(np.int8)
        matrix[matrix == 1] = np.where(rng.random(matrix.shape)[matrix == 1] < 0.5, 1, 2).astype(np.int8)
    if cell is None:
        cell = int(rng.integers(18, 26))
    margin = int(0.55 * cell) + 2
    size_w = (nx - 1) * cell + 2 * margin
    size_h = (ny - 1) * cell + 2 * margin
    img = np.full((size_h, size_w, 3), 255.0) + rng.normal(0, 2.0, (size_h, size_w, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)
    line_c = int(rng.integers(165, 215))  # 浅线
    for k in range(nx):
        x = margin + k * cell
        cv2.line(img, (x, margin), (x, size_h - margin - 1), (line_c,) * 3, 1)
    for k in range(ny):
        y = margin + k * cell
        cv2.line(img, (margin, y), (size_w - margin - 1, y), (line_c,) * 3, 1)
    r = max(3, int(0.47 * cell))
    outline_c = int(rng.integers(140, 185))
    move = 0
    for j in range(ny):
        for i in range(nx):
            v = int(matrix[j, i])
            if v == 0:
                continue
            cx, cy = margin + i * cell, margin + j * cell
            if v == 1:
                cv2.circle(img, (cx, cy), r, (25, 25, 25), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), r, (252, 252, 252), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), r, (outline_c,) * 3, 1, cv2.LINE_AA)
            if numbers:
                move += 1
                fs = cell / 46 * 0.5
                txt = str(move)
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                col = (235, 235, 235) if v == 1 else (30, 30, 30)
                cv2.putText(img, txt, (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, matrix, float(cell), margin
