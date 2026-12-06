#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
围棋棋谱图片识别:图片 → 真实棋盘坐标
====================================

支持两类输入:
* 单张完整棋盘(截图 / 照片 / 透视照片)
* 棋书习题页(一页多张小图,任意 n×m 路数的局部棋盘,边缘棋子可溢出边框)

算法流水线
----------
1. 页面切分   : 自适应阈值提取"线条+棋子"掩码 → 连通域 → 按阅读顺序排出每个棋图
                (标题文字、页眉图例等小连通域被过滤)
2. 网格拟合   : 行/列投影剖面 → 峰值检测 → 等间距网格鲁棒拟合(最小二乘精修),
                路数在峰值数 ±2 内自动搜索,横纵独立 → 支持任意矩形路数;
                正射拟合失败时才回退到"四边形定位 + 透视校正"(照片场景)
3. 棋子分类   : 默认使用 models/cnn.npz 小型 CNN(浅色扫描页),木质/合成盘自动回退
                环形边缘阈值法;可选岭回归(GO_USE_MODEL=1)作对照。
                以格心采样估计局部背景色(抗光照不均);边界交叉点只取盘内半圆盘,
                正确处理溢出边框的半颗棋子;星位、手数数字、最后一手标记不会误判。
4. 坐标输出   : 每图输出 围棋坐标(列跳过 I,行从下往上)、SGF、JSON、ASCII 图
                局部棋图的坐标以该图左下角为 A1

用法
----
    uv run python go_board_recognizer.py data/pages/1.jpg
    uv run python go_board_recognizer.py data/pages/1.jpg --json out/1.json --debug out/1.debug.png
    uv run python go_board_recognizer.py board.jpg --size 19 --sgf out/board.sgf

作为库使用
----------
    from go_board_recognizer import recognize_file
    res = recognize_file("data/pages/1.jpg")
    for d in res["diagrams"]:
        d["black"]  # ["D4", "Q16", ...]
        d["sgf"]    # "(;GM[1]FF[4]SZ[10:10]AB[..]AW[..])"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# 围棋列坐标惯例:跳过字母 I
COL_LETTERS = "ABCDEFGHJKLMNOPQRST"
SUPPORTED_SIZES = (19, 13, 9)
# 分类阈值(可用真值标定,见 tools/tune_thresholds.py)
RING_DENSITY = 3.5
EDGE_COV = 70.0
CORNER_COV = 40.0
CANNY_LO, CANNY_HI = 40, 80
NARROW_GATE = 0.2
NARROW_HALF = 0.5
DIAG_DELTA = 22.0
DIAG_BLACK = 50.0
EXT_TH = 15.0
EXT_LIM = 0.5
EXT_GATE = 0.2

# 编辑器/服务端可临时替换分类器(签名: (view, xs, ys) -> ny×nx int8)
CLASSIFIER_OVERRIDE = None


# ----------------------------------------------------------------------
# 工具:中文路径安全的读写
# ----------------------------------------------------------------------
def imread_unicode(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    return img


def imwrite_unicode(path: str, img: np.ndarray) -> None:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"无法编码图片: {path}")
    buf.tofile(path)


# ----------------------------------------------------------------------
# 1. 页面切分:连通域 → 棋图列表(阅读顺序)
# ----------------------------------------------------------------------
def _line_mask(gray: np.ndarray) -> np.ndarray:
    """深色线条/棋子轮廓 → 白色像素(自适应阈值,抗光照不均与彩色盘面)。"""
    block = max(15, (min(gray.shape) // 20) | 1)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 8
    )


def _components(mask: np.ndarray, min_w: int, min_h: int, min_area: int) -> list[tuple[int, int, int, int]]:
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if bw < min_w or bh < min_h or area < min_area:
            continue
        out.append((int(x), int(y), int(bw), int(bh)))
    return out


def split_diagrams(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """返回每个棋图的 (x, y, w, h),按阅读顺序(先上后下、先左后右)。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Canny 边缘做切分掩码:对照片背景噪声鲁棒(自适应阈值会在噪点处渗流)
    mask = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 20, 60)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    h, w = gray.shape
    boxes = _components(mask, 80, 80, int(0.008 * h * w))
    # 宽/高异常的连通域:可能粘上了页眉/页脚长规线 → 去掉长规线后重新切分
    refined: list[tuple[int, int, int, int]] = []
    for (x, y, bw, bh) in boxes:
        if bw > 2.2 * bh or bh > 2.2 * bw:
            sub = mask[y : y + bh, x : x + bw]
            if bw > 2.2 * bh:
                kern = np.ones((1, max(20, int(0.7 * bw))), np.uint8)
            else:
                kern = np.ones((max(20, int(0.7 * bh)), 1), np.uint8)
            rule = cv2.dilate(cv2.morphologyEx(sub, cv2.MORPH_OPEN, kern), np.ones((3, 3), np.uint8))
            sub2 = sub & ~rule
            subs = _components(sub2, 80, 80, int(0.008 * h * w))
            if subs:
                refined.extend((x + sx, y + sy, sw, sh) for (sx, sy, sw, sh) in subs)
                continue
        if 0.35 <= bw / bh <= 2.8:
            refined.append((x, y, bw, bh))
    boxes = list(dict.fromkeys(refined))
    # 去除嵌套重复(粗边框 Canny 内外双边缘会形成外环+内环两个连通域)
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for b in boxes:
        x, y, bw, bh = b
        nested = any(
            k[0] - 6 <= x and k[1] - 6 <= y and k[0] + k[2] + 6 >= x + bw and k[1] + k[3] + 6 >= y + bh
            for k in kept
        )
        if not nested:
            kept.append(b)
    boxes = kept
    if not boxes:
        return []
    # 阅读顺序:按行聚类(y 中心接近的为同一行),行内按 x
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    med_h = float(np.median([b[3] for b in boxes]))
    rows: list[list[tuple[int, int, int, int]]] = []
    for b in boxes:
        cy = b[1] + b[3] / 2
        if rows and cy - (rows[-1][0][1] + rows[-1][0][3] / 2) < 0.6 * med_h:
            rows[-1].append(b)
        else:
            rows.append([b])
    out = []
    for row in rows:
        out.extend(sorted(row, key=lambda b: b[0]))
    return out


# ----------------------------------------------------------------------
# 2. 网格线峰值与等间距拟合
# ----------------------------------------------------------------------
def _profile_peaks(profile: np.ndarray, min_dist: int) -> np.ndarray:
    """投影剖面上的峰值(非极大值抑制合并近邻峰)。"""
    p = np.convolve(profile, np.ones(5) / 5.0, mode="same")
    thr = max(0.15 * p.max(), p.mean() + 1.5 * p.std())
    cand = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > thr))[0] + 1
    kept: list[int] = []
    for i in cand[np.argsort(p[cand])[::-1]]:
        if all(abs(int(i) - j) >= min_dist for j in kept):
            kept.append(int(i))
    return np.array(sorted(kept), dtype=np.float64)


def _score_grid(
    peaks: np.ndarray, p0: float, s: float, n: int, extent: int
) -> tuple[np.ndarray, int, float] | None:
    """以 p0 为锚、s 为间距生成 n 条网格线,评估与 peaks 的吻合度。

    返回 (网格线坐标, 内点数, 平均残差);不合格返回 None。
    """
    need = max(5, int(0.6 * n))
    for _ in range(3):  # 最小二乘精修迭代
        t = np.round((peaks - p0) / s)
        resid = np.abs(peaks - (p0 + t * s))
        inl = resid < 0.22 * s
        if inl.sum() < need:
            return None
        ti = t[inl]
        # 两条峰落在同一条网格线 → 间距过小(谐波),拒绝
        if len(np.unique(ti)) != len(ti):
            return None
        lo, hi = int(ti.min()), int(ti.max())
        if hi - lo > n:
            # 边框等离群峰撑大跨度:以中位数定窗,修剪到 n 条窗内
            shift0 = int(round(float(np.median(ti)))) - (n - 1) // 2
            keep = inl & (t >= shift0) & (t <= shift0 + n - 1)
            if keep.sum() < need:
                return None
            inl = keep
            ti = t[inl]
            lo, hi = int(ti.min()), int(ti.max())
        if hi - lo < 0.7 * (n - 1):
            return None
        a = np.vstack([np.ones(int(inl.sum())), ti]).T
        coef, *_ = np.linalg.lstsq(a, peaks[inl], rcond=None)
        p0, s = float(coef[0]), float(coef[1])
        if s < 6:
            return None

    t = np.round((peaks - p0) / s)
    resid = np.abs(peaks - (p0 + t * s))
    inl = resid < 0.22 * s
    if inl.sum() < need:
        return None
    ti = t[inl]
    if int(ti.max()) - int(ti.min()) > n:
        shift0 = int(round(float(np.median(ti)))) - (n - 1) // 2
        inl = inl & (t >= shift0) & (t <= shift0 + n - 1)
        if inl.sum() < need:
            return None
        ti = t[inl]
    shift = int(ti.min())
    if int(ti.max()) - shift > n - 1:
        shift = int(ti.max()) - (n - 1)
    pos = p0 + (shift + np.arange(n)) * s
    if pos[0] < -0.6 * s or pos[-1] > extent + 0.6 * s:
        return None
    res = float(resid[inl].mean())
    if res > 0.12 * s:  # 拟合必须"紧",排除松散的谐波假拟合
        return None
    return pos, int(inl.sum()), res


def _fit_axis(peaks: np.ndarray, n: int, extent: int) -> tuple[np.ndarray, int, float] | None:
    """把 n 条等间距网格线鲁棒地拟合到峰值上。"""
    if len(peaks) < max(5, int(0.6 * n)):
        return None
    span = peaks[-1] - peaks[0]
    s_lo, s_hi = span / (2.2 * n), span / (0.55 * n)
    best = None
    cands = []
    for ia in range(len(peaks)):
        for ib in range(ia + 1, len(peaks)):
            s = (peaks[ib] - peaks[ia]) / (n - 1)
            if s < 6 or not (s_lo <= s <= s_hi):
                continue
            cands.append((float(peaks[ia]), float(s)))
    # 外圈线缺失时峰对跨不满 n-1 个间隔:补"相邻峰间距中位数"锚候选
    if len(peaks) >= 3:
        s_est = float(np.median(np.diff(peaks)))
        if s_lo <= s_est <= s_hi:
            for ia in (0, len(peaks) // 2, len(peaks) - 1):
                cands.append((float(peaks[ia]), s_est))
    for p0, s in cands:
        fit = _score_grid(peaks, p0, s, n, extent)
        if fit is None:
            continue
        if best is None or (fit[1], -fit[2]) > (best[1], -best[2]):
            best = fit
    return best


def _fit_axis_supported(
    peaks: np.ndarray, extent: int, profile: np.ndarray
) -> np.ndarray | None:
    """回退估计器:对每个 n 及 ±1 平移统计投影证据支撑线数,支撑相同偏好更小 n。"""
    k = len(peaks)
    thr = max(0.25 * profile.max(), profile.mean() + 2 * profile.std())
    best, best_key = None, None
    for n in range(max(5, k - 2), min(19, k + 6) + 1):
        fit = _fit_axis(peaks, n, extent)
        if fit is None:
            continue
        s = float(np.median(np.diff(fit[0])))
        for sh in (-1, 0, 1):
            p2 = fit[0] + sh * s
            idx = np.clip(np.round(p2).astype(int), 0, len(profile) - 1)
            ev = np.array([profile[max(0, i - 1) : i + 2].max() for i in idx])
            supported = int(np.sum(ev > thr))
            key = (supported, -n, -fit[2])
            if best_key is None or key > best_key:
                best, best_key = p2, key
    return best


def _fit_axis_extent(
    peaks: np.ndarray, extent: int, profile: np.ndarray
) -> np.ndarray | None:
    """主估计器:强证据首/末线定范围 + 精确间距推路数,能找回被遮挡的外圈线。"""
    if len(peaks) < 3:
        return None
    # 精确间距:取最长"连续等距峰段"做最小二乘(中位数不够精,会使路数 round 错)
    d = np.diff(peaks)
    s0 = float(np.median(d))
    runs, cur = [], [0]
    for i, dd in enumerate(d):
        if 0.75 * s0 <= dd <= 1.25 * s0:
            cur.append(i + 1)
        else:
            runs.append(cur)
            cur = [i + 1]
    runs.append(cur)
    run = max(runs, key=len)
    if len(run) >= 3:
        a = np.vstack([np.ones(len(run)), np.arange(len(run))]).T
        coef, *_ = np.linalg.lstsq(a, peaks[run], rcond=None)
        s = float(coef[1])
    else:
        s = s0
    if s < 6:
        return None
    # 晶格相位:以最长等距峰段首峰为锚,最小二乘拟合全部内点峰
    pmax = profile.max()
    anchor = float(peaks[run[0]])
    t = np.round((peaks - anchor) / s)
    resid = np.abs(peaks - (anchor + t * s))
    inl = resid < 0.22 * s
    if inl.sum() < 3:
        return None
    a = np.vstack([np.ones(int(inl.sum())), t[inl]]).T
    coef, *_ = np.linalg.lstsq(a, peaks[inl], rcond=None)
    p0, s = float(coef[0]), float(coef[1])
    if s < 6:
        return None
    ti = t[inl]
    n = int(ti.max() - ti.min()) + 1
    pos = p0 + (int(ti.min()) + np.arange(n)) * s

    def ev(v: float) -> float:
        i = int(round(v))
        if i < 0 or i >= len(profile):
            return 0.0
        return float(profile[max(0, i - 2) : i + 3].max())

    # 窄峰首/末线定范围(网格线半高宽≤6px,棋子顶弧为宽鼓包被排除)
    half = NARROW_HALF * pmax
    narrow = []
    for i in np.where(profile > NARROW_GATE * pmax)[0]:
        if profile[i] < half:
            continue
        l = r = int(i)
        while l > 0 and profile[l - 1] > 0.5 * profile[i]:
            l -= 1
        while r < len(profile) - 1 and profile[r + 1] > 0.5 * profile[i]:
            r += 1
        if r - l <= 6:
            narrow.append(int(i))
    if not narrow:
        return None
    first, last = float(narrow[0]), float(narrow[-1])
    n = int(round((last - first) / s)) + 1
    n = min(19, max(5, n))
    pk = peaks[(peaks >= first - 0.3 * s) & (peaks <= last + 0.3 * s)]
    t = np.round((pk - first) / s)
    resid = np.abs(pk - (first + t * s))
    inl = resid < 0.22 * s
    if inl.sum() < max(5, int(0.6 * n)):
        return None
    ti = t[inl]
    if len(np.unique(ti)) != len(ti) or ti.min() < 0 or ti.max() > n - 1:
        return None
    if ti.max() - ti.min() < 0.7 * (n - 1):
        return None
    a = np.vstack([np.ones(int(inl.sum())), ti]).T
    coef, *_ = np.linalg.lstsq(a, pk[inl], rcond=None)
    p0, s = float(coef[0]), float(coef[1])
    pos = p0 + np.arange(n) * s
    if pos[0] < -0.6 * s or pos[-1] > extent + 0.6 * s:
        return None
    return pos


def _fit_axis_auto(
    peaks: np.ndarray, extent: int, profile: np.ndarray
) -> np.ndarray | None:
    """路数未知:先 extent 主估计,失败回退 supported 搜索。"""
    got = _fit_axis_extent(peaks, extent, profile)
    if got is not None:
        return got
    return _fit_axis_supported(peaks, extent, profile)


def _cluster_weighted(items: list[tuple[float, float]], gap: float, min_weight: float) -> np.ndarray:
    """items: (位置, 权重/线段长度)。间隔聚类 + 权重加权均值,过滤弱簇。"""
    if not items:
        return np.array([], dtype=np.float64)
    items = sorted(items)
    groups = [[items[0]]]
    for v in items[1:]:
        if v[0] - groups[-1][-1][0] <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    out = []
    for g in groups:
        w = sum(l for _, l in g)
        if w >= min_weight:
            out.append(sum(p * l for p, l in g) / w)
    return np.array(out, dtype=np.float64)


def _hough_peaks(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """概率 Hough 线段 → 网格线位置。对棋子遮挡鲁棒。

    只用"足够长的近水平/垂直线段":棋子圆弧只产生短线段被滤除,
    网格线即使被棋子遮断也留有较长可见段。按长度加权聚类得线位置。
    """
    hh, ww = gray.shape
    # 低阈值:棋书网格线常为单像素浅灰线,高阈值会被滞回过滤整条丢弃
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 20, 60)
    segs = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=25,
        minLineLength=int(0.10 * min(hh, ww)),
        maxLineGap=max(6, int(0.012 * min(hh, ww))),  #  bridging 棋子间的小缝隙
    )
    if segs is None:
        return np.array([]), np.array([])
    xs, ys = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if abs(dx) <= 0.36 * abs(dy):  # 近垂直 → x 位置
            xs.append(((x1 + x2) / 2.0, length))
        elif abs(dy) <= 0.36 * abs(dx):  # 近水平 → y 位置
            ys.append(((y1 + y2) / 2.0, length))
    gap = max(5.0, 0.02 * min(hh, ww))
    min_w = 0.30 * min(hh, ww)
    return _cluster_weighted(xs, gap, min_w), _cluster_weighted(ys, gap, min_w)


def _peaks_of(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    px, py = _hough_peaks(gray)
    if len(px) >= 5 and len(py) >= 5:
        return px, py
    # 回退:投影剖面(Hough 失效时,如极低对比度)
    mask = _line_mask(gray)
    hh, ww = mask.shape
    if len(px) < 5:
        px = _profile_peaks(mask.sum(axis=0) / 255.0, max(4, ww // 50))
    if len(py) < 5:
        py = _profile_peaks(mask.sum(axis=1) / 255.0, max(4, hh // 50))
    return px, py


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """按 左上/右上/右下/左下 排序四个角点。"""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]],
        dtype=np.float32,
    )


def find_board_quad(img: np.ndarray) -> np.ndarray | None:
    """返回棋盘四角 (4,2);找不到返回 None。"""
    h, w = img.shape[:2]
    scale = 900.0 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    sh, sw = gray.shape
    img_area = sh * sw

    best_area, best_quad = 0.0, None
    for lo, hi in ((30, 90), (60, 160), (100, 220)):
        edges = cv2.Canny(gray, lo, hi)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = cv2.contourArea(c)
            if area < 0.15 * img_area or area <= best_area:
                continue
            peri = cv2.arcLength(c, True)
            for eps in (0.02, 0.04, 0.06):
                approx = cv2.approxPolyDP(c, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    best_area = area
                    best_quad = approx.reshape(4, 2).astype(np.float32)
                    break
        if best_quad is not None:
            break
    if best_quad is None:
        return None
    return _order_corners(best_quad / scale)


def warp_quad(img: np.ndarray, quad: np.ndarray, out_size: int = 1000) -> np.ndarray:
    dst = np.array(
        [[0, 0], [out_size - 1, 0], [out_size - 1, out_size - 1], [0, out_size - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, m, (out_size, out_size))


def _shift_by_evidence(pos: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """整体平移 ±1 格,用投影证据选最优:找回未被检为峰的外圈网格线。"""
    s = float(np.median(np.diff(pos)))
    best, best_score = pos, -1.0
    for sh in (-1, 0, 1):
        p2 = pos + sh * s
        idx = np.clip(np.round(p2).astype(int), 0, len(profile) - 1)
        score = float(sum(profile[max(0, i - 2) : i + 3].max() for i in idx))
        if score > best_score:
            best, best_score = p2, score
    return best


def _independent_centers(view: np.ndarray, s: float) -> list[tuple[float, float]]:
    """不依赖网格的棋子中心:黑=距离变换峰,白=Hough 圆。"""
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (gray < otsu).astype(np.uint8)
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
    kk = max(3, int(0.7 * s) | 1)
    mx = cv2.dilate(dist, np.ones((kk, kk), np.uint8))
    by, bx = np.where((dist == mx) & (dist > 0.30 * s))
    pts = [(float(x), float(y)) for x, y in zip(bx, by)]
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=0.7 * s,
        param1=60, param2=22, minRadius=int(0.33 * s), maxRadius=int(0.55 * s),
    )
    if circles is not None:
        pts += [(float(c[0]), float(c[1])) for c in circles.reshape(-1, 3)]
    return pts


def _extend_axis(pos: np.ndarray, prof: np.ndarray, coords: list[float], extent: int) -> np.ndarray:
    """向外扩展网格:下一格有线(窄峰)证据或有棋子中心落在该线时才纳入。"""
    s = float(np.median(np.diff(pos)))
    pmax = prof.max()

    def narrow_at(v: float) -> bool:
        i = int(round(v))
        if i < 0 or i >= len(prof):
            return False
        if prof[i] < EXT_GATE * pmax:
            return False
        if i in (0, len(prof) - 1):
            return True  # 边缘线宽度不可靠,有证据即认
        l = r = i
        while l > 0 and prof[l - 1] > 0.5 * prof[i]:
            l -= 1
        while r < len(prof) - 1 and prof[r + 1] > 0.5 * prof[i]:
            r += 1
        return r - l <= 6

    def center_at(v: float) -> bool:
        return any(abs(c - v) < 0.30 * s for c in coords)

    while len(pos) < 19 and pos[0] - s >= -0.6 * s:
        nxt = pos[0] - s
        if narrow_at(nxt) or center_at(nxt):
            pos = np.concatenate([[nxt], pos])
        else:
            break
    while len(pos) < 19 and pos[-1] + s <= extent + 0.6 * s:
        nxt = pos[-1] + s
        if narrow_at(nxt) or center_at(nxt):
            pos = np.concatenate([pos, [nxt]])
        else:
            break
    return pos


def _dark_line_map(gray: np.ndarray, s: float) -> np.ndarray:
    """black-hat:背景(大核闭运算)− 原图 → 突出暗细线,抵消纸面渐变/光照不均。"""
    g = gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)
    k = max(15, int(round(2.5 * s)) | 1)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.subtract(bg, g).astype(np.float64)


def _line_dip(dark: np.ndarray, v: float, other: np.ndarray, s: float, axis: int) -> float:
    """候选线在"格点中点"处的暗线证据(dark 越大越有线),避开棋子遮挡。"""
    gh, gw = dark.shape
    vals, base = [], []
    for t in other:
        q = t + 0.5 * s
        if axis == 0:  # 垂直线 x=v
            y = int(round(q))
            x = int(round(v))
            if not (0 <= y < gh):
                continue
            if 0 <= x < gw:
                vals.append(dark[y, x])
            for dv in (-0.30 * s, 0.30 * s):
                xx = int(round(v + dv))
                if 0 <= xx < gw:
                    base.append(dark[y, xx])
        else:  # 水平线 y=v
            x = int(round(q))
            y = int(round(v))
            if not (0 <= x < gw):
                continue
            if 0 <= y < gh:
                vals.append(dark[y, x])
            for dv in (-0.30 * s, 0.30 * s):
                yy = int(round(v + dv))
                if 0 <= yy < gh:
                    base.append(dark[yy, x])
    if len(vals) < 4 or len(base) < 4:
        return 0.0
    return float(np.median(vals) - np.median(base))


def _extend_axis_dark(pos: np.ndarray, other: np.ndarray, dark: np.ndarray, axis: int, extent: int) -> np.ndarray:
    """用连续 black-hat 证据向外扩展网格(浅线在二值掩码丢失,但黑帽响应明显)。"""
    s = float(np.median(np.diff(pos)))
    while len(pos) < 19 and pos[0] - s >= -0.6 * s:
        nxt = pos[0] - s
        if _line_dip(dark, nxt, other, s, axis) > 10:
            pos = np.concatenate([[nxt], pos])
        else:
            break
    while len(pos) < 19 and pos[-1] + s <= extent + 0.6 * s:
        nxt = pos[-1] + s
        if _line_dip(dark, nxt, other, s, axis) > 10:
            pos = np.concatenate([pos, [nxt]])
        else:
            break
    return pos


def detect_grid(
    view: np.ndarray, size_hint: int | None = None,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """在(近正射)视图上拟合网格,返回 (xs, ys, n_x==len(xs));失败返回 None。

    region: 有效区域(视图坐标),用于屏蔽邻图/页边干扰(只放宽 ~1 格余量)。
    """
    px, py = _peaks_of(view)
    hh, ww = view.shape[:2]
    mask = _line_mask(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
    cx = mask.sum(axis=0) / 255.0
    cy = mask.sum(axis=1) / 255.0
    if region is not None:
        rx0, ry0, rx1, ry1 = region
        m = int(0.10 * max(rx1 - rx0, ry1 - ry0)) + 2
        px = px[(px >= rx0 - m) & (px <= rx1 + m)]
        py = py[(py >= ry0 - m) & (py <= ry1 + m)]
        cx[: max(0, rx0 - m)] = 0
        cx[min(ww, rx1 + m + 1):] = 0
        cy[: max(0, ry0 - m)] = 0
        cy[min(hh, ry1 + m + 1):] = 0
    if size_hint:
        if isinstance(size_hint, (tuple, list)):
            hx, hy = int(size_hint[0]), int(size_hint[1])
        else:
            hx = hy = int(size_hint)
        fx = _fit_axis(px, hx, ww)
        fy = _fit_axis(py, hy, hh)
        if fx is None or fy is None:
            return None
        xs = _shift_by_evidence(fx[0], cx)
        ys = _shift_by_evidence(fy[0], cy)
    else:
        xs = _fit_axis_auto(px, ww, cx)
        ys = _fit_axis_auto(py, hh, cy)
        if xs is None or ys is None:
            return None
        # 用独立棋子中心/窄线证据向外补格(治外圈行/列少计)
        s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
        centers = _independent_centers(view, s)
        xs = _extend_axis(xs, cx, [c[0] for c in centers], ww)
        ys = _extend_axis(ys, cy, [c[1] for c in centers], hh)
    return xs, ys, len(xs)


def locate_grid(
    crop: np.ndarray, size_hint: int | None = None,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int] | None:
    """返回 (工作视图, xs, ys, 视图在crop中的x偏移, y偏移)。

    先正射拟合,失败回退透视校正(照片场景)。region 仅用于正射视图屏蔽邻图。
    """
    attempts = [(crop, region)]
    quad = find_board_quad(crop)
    if quad is not None:
        attempts.append((warp_quad(crop, quad), None))
    best = None
    best_score = -1
    for view, reg in attempts:
        got = detect_grid(view, size_hint, reg)
        if got is None:
            continue
        xs, ys, _ = got
        # 透视照片的倾斜 crop 可能给出"部分假拟合";正射 warp 视图网格更完整 → 选规模更大者
        score = len(xs) * len(ys)
        if score <= best_score:
            continue
        best_score = score
        hh, ww = view.shape[:2]
        s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
        pad = int(np.ceil(0.6 * s)) + 2
        x0 = max(0, int(round(xs[0])) - pad)
        y0 = max(0, int(round(ys[0])) - pad)
        x1 = min(ww, int(round(xs[-1])) + pad + 1)
        y1 = min(hh, int(round(ys[-1])) + pad + 1)
        best = (view[y0:y1, x0:x1], xs - x0, ys - y0, x0, y0)
    return best


# ----------------------------------------------------------------------
# 3. 棋子分类
# ----------------------------------------------------------------------
def classify_stones(view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """返回 ny×nx 矩阵:0=空, 1=黑, 2=白(行从上到下)。

    边界交叉点的采样圆盘裁剪到网格矩形内 → 溢出边框的半颗棋子也能正确分类。
    """
    nx, ny = len(xs), len(ys)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    # 补边距:边界交叉点采样窗可能超出视图(上/左边距不足),replicate 补齐避免越界跳过
    rr0 = int(np.ceil(0.55 * s)) + 1
    view = cv2.copyMakeBorder(view, rr0, rr0, rr0, rr0, cv2.BORDER_REPLICATE)
    xs, ys = xs + rr0, ys + rr0
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    # 低阈值:棋书白子描边常与网格线同色(浅灰),高阈值会漏
    edges = cv2.Canny(gray, CANNY_LO, CANNY_HI)
    hh, ww = gray.shape

    rr = int(np.ceil(0.55 * s))
    yy, xx = np.mgrid[-rr : rr + 1, -rr : rr + 1]
    d2 = xx * xx + yy * yy
    disk0 = d2 <= (0.40 * s) ** 2
    ring0 = (d2 >= (0.40 * s) ** 2) & (d2 <= (0.52 * s) ** 2)
    # 离轴圆环:剔除横竖轴附近(网格线穿过处),只留圆弧 → 空点≈0、白子≈6
    axis = (np.abs(xx) < 0.18 * s) | (np.abs(yy) < 0.18 * s)
    ring0 = ring0 & ~axis
    bgm = d2 <= (0.14 * s) ** 2
    win = 2 * rr + 1
    gx0, gx1 = xs[0] - 0.5, xs[-1] + 0.5
    gy0, gy1 = ys[0] - 0.5, ys[-1] + 0.5

    def window(cx: float, cy: float):
        x0 = int(round(cx)) - rr
        y0 = int(round(cy)) - rr
        if x0 < 0 or y0 < 0 or x0 + win > ww or y0 + win > hh:
            return None
        sl = np.s_[y0 : y0 + win, x0 : x0 + win]
        return val[sl], sat[sl], edges[sl], x0, y0

    # 背景色:格心(四个交叉点正中)几乎不可能被棋子覆盖
    bg_v = np.full((ny - 1, nx - 1), np.nan)
    bg_s = np.full((ny - 1, nx - 1), np.nan)
    for j in range(ny - 1):
        for i in range(nx - 1):
            w = window((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2)
            if w is not None:
                bg_v[j, i] = np.median(w[0][bgm])
                bg_s[j, i] = np.median(w[1][bgm])
    gv = float(np.nanmedian(bg_v)) if np.any(~np.isnan(bg_v)) else 180.0
    gs = float(np.nanmedian(bg_s)) if np.any(~np.isnan(bg_s)) else 100.0
    bg_v = np.where(np.isnan(bg_v), gv, bg_v)
    bg_s = np.where(np.isnan(bg_s), gs, bg_s)

    matrix = np.zeros((ny, nx), dtype=np.int8)
    for j in range(ny):
        for i in range(nx):
            w = window(xs[i], ys[j])
            if w is None:
                continue
            vv, ss, ee, x0, y0 = w
            # 采样区域裁剪到盘内(处理边界半子);x0/y0 已含 -rr,需补回
            wx = x0 + rr + xx
            wy = y0 + rr + yy
            inside = (wx >= gx0) & (wx <= gx1) & (wy >= gy0) & (wy <= gy1)
            disk = disk0 & inside
            ring = ring0 & inside
            if disk.sum() < 20:
                continue
            v, ss_d = vv[disk], ss[disk]
            med_v, med_s = float(np.median(v)), float(np.median(ss_d))
            # 局部背景:周围至多 4 个格心的中位数(抗光照渐变/阴影)
            j0, j1 = max(0, j - 1), min(ny - 1, j + 1)
            i0, i1 = max(0, i - 1), min(nx - 1, i + 1)
            lv = float(np.median(bg_v[j0:j1, i0:i1]))
            ls = float(np.median(bg_s[j0:j1, i0:i1]))

            # 黑子:大部分像素显著暗于背景(星点小圆点占比极小,不会命中)
            dark_frac = float(np.mean(v < 0.5 * lv))
            if dark_frac > 0.55 and med_v < 0.6 * lv:
                matrix[j, i] = 1
                continue

            if ls > 45:
                # 彩色盘面(木质等):白子 = 低饱和 + 高亮,与背景明显不同
                white_frac = float(np.mean((ss_d < ls - 35) & (v > lv - 18)))
                if med_s < ls - 35 and med_v > lv - 18 and white_frac > 0.5:
                    matrix[j, i] = 2
            else:
                # 浅色盘面(白/灰背景):颜色不可分,用圆形轮廓边缘密度
                if ring.sum() < 20:
                    continue
                # 离轴边缘密度 ∝ 1/s,用 density*s 归一化:空点≈0,白子圆弧≈6~10
                ring_density = float(np.mean(ee[ring] > 0))
                is_edge = i in (0, nx - 1) or j in (0, ny - 1)
                if is_edge:
                    # 边界用形状判据:真实跨线白子离轴边缘成连续半圆弧(角跨度大),
                    # 邻子渗扰仅短弧 → 按角跨度判定,避免密度阈值在漏/多间摇摆
                    sel = ee[ring] > 0
                    if int(sel.sum()) >= 8:
                        ang = np.sort(np.degrees(np.arctan2(yy[ring][sel], xx[ring][sel])) % 360)
                        gaps = np.diff(np.concatenate([ang, [ang[0] + 360]]))
                        coverage = 360.0 - float(gaps.max())
                    else:
                        coverage = 0.0
                    cov_thr = CORNER_COV if (i in (0, nx - 1) and j in (0, ny - 1)) else EDGE_COV
                    if coverage > cov_thr and med_v > 0.55 * lv:
                        matrix[j, i] = 2
                elif ring_density * s > RING_DENSITY and med_v > 0.55 * lv:
                    matrix[j, i] = 2
    return matrix


# ----------------------------------------------------------------------
# 4. 坐标与格式输出
# ----------------------------------------------------------------------
def coord_label(i: int, j: int, ny: int) -> str:
    """(列i, 行j[从上到下]) → 围棋坐标,如 (3,15) → D4(19路)。"""
    return f"{COL_LETTERS[i]}{ny - j}"


def to_sgf(matrix: np.ndarray) -> str:
    ny, nx = matrix.shape
    ab, aw = [], []
    for j in range(ny):
        for i in range(nx):
            v = int(matrix[j, i])
            if v:
                tag = chr(ord("a") + i) + chr(ord("a") + j)
                (ab if v == 1 else aw).append(f"[{tag}]")
    sz = f"{nx}" if nx == ny else f"{nx}:{ny}"
    out = f"(;GM[1]FF[4]CA[UTF-8]SZ[{sz}]"
    if ab:
        out += "AB" + "".join(ab)
    if aw:
        out += "AW" + "".join(aw)
    return out + ")"


def ascii_diagram(matrix: np.ndarray) -> str:
    ny, nx = matrix.shape
    header = "   " + " ".join(COL_LETTERS[:nx])
    lines = [header]
    for j in range(ny):
        row = " ".join(".XO"[int(matrix[j, i])] for i in range(nx))
        lines.append(f"{ny - j:2d} {row}")
    lines.append(header)
    return "\n".join(lines)


def build_result(matrix: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> dict:
    ny, nx = matrix.shape
    black, white = [], []
    for j in range(ny):
        for i in range(nx):
            v = int(matrix[j, i])
            if v == 1:
                black.append(coord_label(i, j, ny))
            elif v == 2:
                white.append(coord_label(i, j, ny))
    return {
        "bbox": list(bbox) if bbox else None,
        "size": [nx, ny],
        "black_count": len(black),
        "white_count": len(white),
        "black": black,
        "white": white,
        "sgf": to_sgf(matrix),
        "matrix": matrix.tolist(),
        "ascii": ascii_diagram(matrix),
    }


# ----------------------------------------------------------------------
# 5. 调试可视化
# ----------------------------------------------------------------------
def draw_debug(
    img: np.ndarray,
    items: list[tuple[tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """items: (bbox, 整页绝对xs, 整页绝对ys, matrix);在整页上叠加识别结果。"""
    out = img.copy()
    for idx, (bbox, xs, ys, matrix) in enumerate(items, 1):
        bx, by, bw, bh = bbox
        s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
        for j in range(len(ys)):
            for i in range(len(xs)):
                c = (int(round(xs[i])), int(round(ys[j])))
                v = int(matrix[j, i])
                if v == 1:  # 黑子 → 红圈
                    cv2.circle(out, c, int(0.42 * s), (0, 0, 255), 2)
                elif v == 2:  # 白子 → 蓝圈
                    cv2.circle(out, c, int(0.42 * s), (255, 0, 0), 2)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (0, 160, 0), 2)
        cv2.putText(out, f"#{idx}", (bx + 4, by + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, f"#{idx}", (bx + 4, by + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


# ----------------------------------------------------------------------
# 6. 对外接口与 CLI
# ----------------------------------------------------------------------
def classify_diag(view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """对角线采样分类:网格线只走横竖,对角线无干扰。

    内圈 (±0.25s,±0.25s):黑子暗、白/空亮;
    外圈对角 (0.42~0.54s 处):白子描边暗、空点亮 → 三者可分。
    """
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY).astype(np.float32)
    nx, ny = len(xs), len(ys)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    hh, ww = gray.shape
    # 盘面亮度(格心采样,避开棋子),用于相对阈值
    bg = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            x = int(round((xs[i] + xs[i + 1]) / 2))
            y = int(round((ys[j] + ys[j + 1]) / 2))
            if 0 <= x < ww and 0 <= y < hh:
                bg.append(float(gray[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].mean()))
    gv = float(np.median(bg)) if bg else 255.0
    gx0, gx1 = xs[0] - 0.3 * s, xs[-1] + 0.3 * s
    gy0, gy1 = ys[0] - 0.3 * s, ys[-1] + 0.3 * s

    def val(x, y):
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= ww or yi >= hh:
            return None
        return float(gray[max(0, yi - 1) : yi + 2, max(0, xi - 1) : xi + 2].mean())

    def val_min(x, y):
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= ww or yi >= hh:
            return None
        return float(gray[max(0, yi - 1) : yi + 2, max(0, xi - 1) : xi + 2].min())

    M = np.zeros((ny, nx), dtype=np.int8)
    for j in range(ny):
        for i in range(nx):
            cx, cy = xs[i], ys[j]
            inner = []
            for dx in (-1, 1):
                for dy in (-1, 1):
                    x, y = cx + dx * 0.25 * s, cy + dy * 0.25 * s
                    if gx0 <= x <= gx1 and gy0 <= y <= gy1:
                        v = val(x, y)
                        if v is not None:
                            inner.append(v)
            if not inner:
                continue
            inner_min, inner_mean = min(inner), float(np.mean(inner))
            if inner_min < gv - DIAG_BLACK:
                M[j, i] = 1  # 黑子
                continue
            ring = []
            for dx in (-1, 1):
                for dy in (-1, 1):
                    for r in (0.42, 0.46, 0.50, 0.54):
                        x = cx + dx * r * s * 0.7071
                        y = cy + dy * r * s * 0.7071
                        if gx0 <= x <= gx1 and gy0 <= y <= gy1:
                            v = val_min(x, y)
                            if v is not None:
                                ring.append(v)
            ring_med = float(np.median(ring)) if ring else inner_mean
            if inner_mean > gv - 45 and ring_med < inner_mean - DIAG_DELTA:
                M[j, i] = 2  # 白子(内亮 + 外圈暗)
    return M


def cross_bright_white(view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """用"网格线应穿过空点中心"补检淡描边白子:

    空点:横竖线在中心交叉→中心像素暗;黑子:暗;白子:不透明盖住线→中心十字与圆盘皆亮。
    判据:中心十字最小值不暗 且 圆盘中位亮度高 → 白子。
    """
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ny, nx = len(ys), len(xs)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    r = max(3, int(0.40 * s))
    hh, ww = gray.shape
    rr = int(np.ceil(0.55 * s))
    M = np.zeros((ny, nx), dtype=np.int8)
    for j in range(ny):
        for i in range(nx):
            cx, cy = int(round(xs[i])), int(round(ys[j]))
            if cx - rr < 0 or cy - rr < 0 or cx + rr >= ww or cy + rr >= hh:
                continue
            w = 3
            cross_min = float(min(
                gray[cy, max(0, cx - w) : cx + w + 1].min(),
                gray[max(0, cy - w) : cy + w + 1, cx].min(),
            ))
            if cross_min <= otsu + 8:  # 有线穿过中心 → 空/黑(otsu retval 常等于线灰度)
                continue
            win = gray[cy - rr : cy + rr + 1, cx - rr : cx + rr + 1]
            yy, xx = np.mgrid[-rr : rr + 1, -rr : rr + 1]
            d2 = xx * xx + yy * yy
            m = d2 <= (0.38 * s) ** 2
            ring = (d2 >= (0.40 * s) ** 2) & (d2 <= (0.55 * s) ** 2)
            ring &= ~((np.abs(xx) < 0.18 * s) | (np.abs(yy) < 0.18 * s))  # 去轴(网格线)
            dm = float(np.median(win[m])) if m.sum() > 10 else 0.0
            rm = float(np.median(win[ring])) if ring.sum() > 10 else dm
            # 白子:中心≈圆盘(线被盖住) 且 外圈离轴有浅色边缘(略暗于盘面)
            if dm > otsu + 20 and dm - cross_min < 15 and dm - rm > 4:
                M[j, i] = 2
    return M


def stone_patch_feat(crop: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    """交点邻域特征:BGR/灰度 9×9 缩略 + 5 项统计(train_model 与推理共用)。"""
    half = max(6, int(0.55 * s))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    w = 2 * half + 1
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(crop.shape[1], x0 + w), min(crop.shape[0], y0 + w)
    canvas = np.zeros((w, w, 3), np.uint8)
    if x1c > x0c and y1c > y0c:
        canvas[y0c - y0 : y1c - y0, x0c - x0 : x1c - x0] = crop[y0c:y1c, x0c:x1c]
    small = cv2.resize(canvas, (9, 9), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    gsmall = cv2.resize(g, (9, 9), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    d2 = xx * xx + yy * yy
    disk = d2 <= (0.40 * s) ** 2
    ring = (d2 >= (0.40 * s) ** 2) & (d2 <= (0.52 * s) ** 2)
    if disk.sum() < 10:
        disk = d2 <= (half * 0.8) ** 2
    if ring.sum() < 10:
        ring = disk
    stats = np.array([
        float(np.median(v[disk])),
        float(np.median(ss[disk])),
        float(np.mean(g[disk] < 110)),
        float(np.mean(ss[disk] < 40)),
        float(np.mean(g[ring] < 200)),
    ], np.float32)
    return np.concatenate([
        small.astype(np.float32).ravel() / 255.0,
        gsmall.astype(np.float32).ravel() / 255.0,
        stats / 255.0,
    ])


_CNN: object = None


def _load_cnn():
    global _CNN
    if os.environ.get("GO_NO_CNN") == "1":
        return None  # 可用 GO_NO_CNN=1 关闭
    if _CNN is False:
        return None
    if _CNN is None:
        p = Path(__file__).resolve().parent / "models" / "cnn.npz"
        if not p.exists():
            _CNN = False
            return None
        import cnn_model

        net = cnn_model.CNN(in_c=3, size=16)
        net.load(str(p))
        _CNN = net
    return _CNN


def _cnn_patch(view: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    half = max(6, int(0.55 * s))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    ww = 2 * half + 1
    canvas = np.zeros((ww, ww, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(view.shape[1], x0 + ww), min(view.shape[0], y0 + ww)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = view[sy0:sy1, sx0:sx1]
    small = cv2.resize(canvas, (16, 16), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).transpose(2, 0, 1) / 255.0


def classify_with_cnn(view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray | None:
    net = _load_cnn()
    if net is None:
        return None
    nx, ny = len(xs), len(ys)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    rr = int(np.ceil(0.55 * s)) + 1
    view = cv2.copyMakeBorder(view, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
    xs, ys = xs + rr, ys + rr
    # 适用范围门限:仅浅色、浅线扫描页(训练分布);其他盘面回退环带法
    hsv0 = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    g0 = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    sat_vals, line_vals = [], []
    for j in range(ny - 1):
        for i in range(nx - 1):
            cxx = int(round((xs[i] + xs[i + 1]) / 2))
            cyy = int(round((ys[j] + ys[j + 1]) / 2))
            sat_vals.append(float(hsv0[max(0, cyy - 2) : cyy + 3, max(0, cxx - 2) : cxx + 3, 1].mean()))
    for j in range(ny):
        for i in range(nx - 1):
            cxx = int(round(xs[i] + 0.5 * s))
            cyy = int(round(ys[j]))
            if 0 <= cyy < g0.shape[0] and 0 <= cxx < g0.shape[1]:
                line_vals.append(float(g0[cyy, cxx]))
    gs_med = float(np.median(sat_vals)) if sat_vals else 100.0
    dark_lines = [v for v in line_vals if v < 235]
    line_med = float(np.median(dark_lines)) if dark_lines else 0.0
    if gs_med > 45 or line_med < 120:
        return None
    patches = [_cnn_patch(view, xs[i], ys[j], s) for j in range(ny) for i in range(nx)]
    X = np.stack(patches)
    pred = net.forward(X).argmax(1).reshape(ny, nx)
    return pred.astype(np.int8)


_MODEL: object = None


def _load_model():
    global _MODEL
    if os.environ.get("GO_USE_MODEL") != "1":
        return None  # 默认关闭:小样本学习分类器此前未稳定超过环带法,按需启用
    if _MODEL is False:
        return None
    if _MODEL is None:
        p = Path(__file__).resolve().parent / "models" / "model.npz"
        if p.exists():
            d = np.load(p)
            _MODEL = (d["W"], d["b"], d["mu"], d["sd"])
        else:
            _MODEL = False
    return _MODEL or None


def classify_with_model(view: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray | None:
    """用训练好的轻量分类器逐交点判 空/黑/白;无模型返回 None。"""
    m = _load_model()
    if m is None:
        return None
    W, b, mu, sd = m
    nx, ny = len(xs), len(ys)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    rr = int(np.ceil(0.55 * s)) + 1
    view = cv2.copyMakeBorder(view, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
    xs, ys = xs + rr, ys + rr
    # 适用范围门限:仅浅色盘面(低饱和)且网格线较浅的扫描页;其余回退环带法
    hsv0 = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    g0 = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    sat_vals, line_vals = [], []
    for j in range(ny - 1):
        for i in range(nx - 1):
            cx = int(round((xs[i] + xs[i + 1]) / 2))
            cy = int(round((ys[j] + ys[j + 1]) / 2))
            sat_vals.append(float(hsv0[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3, 1].mean()))
    for j in range(ny):
        for i in range(nx - 1):
            cx = int(round(xs[i] + 0.5 * s))
            cy = int(round(ys[j]))
            if 0 <= cy < g0.shape[0] and 0 <= cx < g0.shape[1]:
                line_vals.append(float(g0[cy, cx]))
    gs_med = float(np.median(sat_vals)) if sat_vals else 100.0
    dark_lines = [v for v in line_vals if v < 235]
    line_med = float(np.median(dark_lines)) if dark_lines else 0.0
    if gs_med > 45 or line_med < 120:
        return None
    feats = []
    for j in range(ny):
        for i in range(nx):
            feats.append(stone_patch_feat(view, xs[i], ys[j], s))
    X = np.array(feats, np.float32)
    pred = np.argmax((X - mu) / sd @ W + b, axis=1).reshape(ny, nx)
    return pred.astype(np.int8)


def trim_spurious_edges(
    matrix: np.ndarray, xs: np.ndarray, ys: np.ndarray, bbox: list[int], s: float,
    lo_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """去掉落在棋图框外、或完全空白的首/末行或列。

    棋书页上相邻棋图/页边常留下一条线,识别时可能被当成外圈空行/空列。
    返回 (matrix, xs, ys, 左删, 右删, 上删, 下删)。
    """
    x, y, w, h = bbox
    lo, hi = lo_frac * s, 0.65 * s

    def outside(pos: float, edge: int, before: bool) -> bool:
        d = edge - pos if before else pos - edge
        return d > 0 and lo <= d <= hi

    li = 1 if outside(float(xs[0]), x, True) else 0
    ri = len(xs) - 2 if outside(float(xs[-1]), x + w, False) else len(xs) - 1
    ti = 1 if outside(float(ys[0]), y, True) else 0
    bi = len(ys) - 2 if outside(float(ys[-1]), y + h, False) else len(ys) - 1

    # 完全空白、又落在棋图框外的首/末行或列:通常是页边/相邻棋图多出来的一行
    if li == 0 and xs[0] < x and not np.any(matrix[:, 0]):
        li = 1
    if ri == len(xs) - 1 and xs[-1] > x + w and not np.any(matrix[:, -1]):
        ri = len(xs) - 2
    if ti == 0 and ys[0] < y and not np.any(matrix[0, :]):
        ti = 1
    if bi == len(ys) - 1 and ys[-1] > y + h and not np.any(matrix[-1, :]):
        bi = len(ys) - 2

    if (li, ri, ti, bi) == (0, len(xs) - 1, 0, len(ys) - 1):
        return matrix, xs, ys, 0, 0, 0, 0
    return (
        matrix[ti : bi + 1, li : ri + 1],
        xs[li : ri + 1],
        ys[ti : bi + 1],
        int(li),
        int(len(xs) - 1 - ri),
        int(ti),
        int(len(ys) - 1 - bi),
    )


def _black_centers(img: np.ndarray, bbox: list[int]) -> list[tuple[float, float]]:
    """在棋图附近找黑子中心(形态学开运算去掉细线)。"""
    x, y, w, h = bbox
    x0, y0 = max(0, x - 4), max(0, y - 4)
    x1, y1 = min(img.shape[1], x + w + 4), min(img.shape[0], y + h + 4)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    mask = (gray < 100).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    pts = []
    for i in range(1, num):
        _, _, bw, bh, area = stats[i]
        if 35 <= area <= 500 and 6 <= bw <= 24 and 6 <= bh <= 24:
            pts.append((float(cent[i][0] + x0), float(cent[i][1] + y0)))
    return pts


def _estimate_spacing(vals: list[float], s0: float) -> float:
    """用黑子中心的最小相邻间距估计格距(允许初始格距是实际的一半)。"""
    vals = sorted(float(v) for v in vals)
    uniq: list[float] = []
    for v in vals:
        if not uniq or v - uniq[-1] > 2.0:
            uniq.append(v)
        else:
            uniq[-1] = (uniq[-1] + v) / 2.0
    if len(uniq) < 2:
        return s0
    ds = [b - a for a, b in zip(uniq, uniq[1:]) if b - a > 1.0]
    if not ds:
        return s0
    d = min(ds)
    if d < 0.4 * s0 or d > 3.2 * s0:
        return s0
    return d


def _lattice(vals: list[float], s: float, lo: float, hi: float) -> np.ndarray:
    """用石心相位的规则格线,覆盖 [lo, hi] 并允许外扩半格。"""
    phase = float(np.median([v % s for v in vals]))
    k = int(np.ceil((lo - phase) / s))
    p0 = phase + k * s
    if p0 - s >= lo - 0.5 * s:
        p0 -= s
    n = int(np.floor((hi + 0.5 * s - p0) / s)) + 1
    return p0 + s * np.arange(max(n, 2))


def _cluster_coords(vals: list[float], tol: float = 2.0) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(vals):
        if not out or v - out[-1][-1] > tol:
            out.append([v])
        else:
            out[-1].append(v)
    return [float(np.mean(g)) for g in out]


def _axis_from_stones(
    vals: list[float], s_line: float, lo: float, hi: float,
    line_pos: np.ndarray | None = None, force: bool = False,
) -> tuple[np.ndarray | None, str | None]:
    """用棋子中心重建一条轴。

    force=False 时,只在该轴格距明显不同、或石心到线网格的残差较大时替换。
    返回 (新格线, 原因);不替换时原因为 None。
    """
    u = _cluster_coords(vals)
    if len(u) < 3:
        return None, None
    ds = [b - a for a, b in zip(u, u[1:]) if b - a > 1.0]
    if not ds:
        return None, None
    ss = min(ds)
    ratio = ss / s_line if s_line > 0 else 1.0
    spacing_bad = not (0.87 <= ratio <= 1.15)
    if ss < 0.4 * s_line or ss > 2.5 * s_line:
        return None, None
    line_res = 0.0
    if line_pos is not None and len(line_pos):
        line_res = float(np.median([min(abs(v - p) for p in line_pos) for v in u]))
    if not force:
        if not spacing_bad and line_res <= 0.18 * s_line:
            return None, None
        reason = "spacing" if spacing_bad else "phase"
    else:
        reason = "force"
    best = (1e18, 0.0)
    for p in np.arange(0.0, ss, 0.5):
        res = float(sum(min(abs((v - p) % ss), ss - abs((v - p) % ss)) for v in u))
        if res < best[0]:
            best = (res, float(p))
    p = best[1]
    k = int(np.ceil((lo - p) / ss))
    start = p + k * ss
    if start - ss >= lo - 0.5 * ss:
        start -= ss
    n = int(np.floor((hi + 0.5 * ss - start) / ss)) + 1
    lines = start + ss * np.arange(max(n, 2))
    while len(lines) > 2 and lines[0] < lo - 0.01 * ss:
        lines = lines[1:]
    while len(lines) > 2 and lines[-1] > hi + 0.01 * ss:
        lines = lines[:-1]
    if reason == "phase" and line_pos is not None:
        # 相位修正不改变路数:从重建的格线中取与当前网格同样数量、
        # 中心最接近的一段,避免多出/少掉一行。
        n_keep = len(line_pos)
        if len(lines) < n_keep:
            return None, None
        if len(lines) > n_keep:
            line_center = (line_pos[0] + line_pos[-1]) / 2.0
            best = None
            for st in range(len(lines) - n_keep + 1):
                w = lines[st : st + n_keep]
                center = (w[0] + w[-1]) / 2.0
                res = sum(min(abs(v - q) for q in w) for v in u)
                score = abs(center - line_center) / s_line + res / (len(u) * s_line)
                if best is None or score < best[0]:
                    best = (score, w)
            lines = best[1]
        lat_res = float(np.median([min(abs(v - q) for q in lines) for v in u]))
        if lat_res > 0.6 * line_res or lat_res > 0.12 * s_line:
            return None, None
    return lines, reason


def stone_lattice_grid(
    img: np.ndarray, bbox: list[int], xs: np.ndarray, ys: np.ndarray, s: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """先按棋子中心定格子:修正双倍密度/漏线的轴,再返回新格线。"""
    x, y, w, h = bbox
    pad = int(np.ceil(1.2 * s)) + 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    pts = _independent_centers(img[y0:y1, x0:x1], s)
    pts = [(px + x0, py + y0) for px, py in pts]
    pts = [
        p for p in pts
        if x - 0.5 * s <= p[0] <= x + w + 0.5 * s
        and y - 0.5 * s <= p[1] <= y + h + 0.5 * s
    ]
    if len(pts) < 5:
        return None
    cx = [p[0] for p in pts]
    cy = [p[1] for p in pts]
    s_line_x = float(np.median(np.diff(xs)))
    s_line_y = float(np.median(np.diff(ys)))
    nx, rx = _axis_from_stones(cx, s_line_x, x, x + w, xs, force=False)
    ny, ry = _axis_from_stones(cy, s_line_y, y, y + h, ys, force=False)
    # 一个轴按"格距"重建时,另一轴也按棋子中心重建,避免只修一半;
    # 仅相位修正时不强制改另一轴。
    if nx is not None and ny is None and rx == "spacing":
        ny, _ = _axis_from_stones(cy, s_line_y, y, y + h, ys, force=True)
    if ny is not None and nx is None and ry == "spacing":
        nx, _ = _axis_from_stones(cx, s_line_x, x, x + w, xs, force=True)
    if nx is None and ny is None:
        return None
    return (nx if nx is not None else xs), (ny if ny is not None else ys)


def auto_align_grid(
    img: np.ndarray, bbox: list[int], xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """用黑子中心拟合规则格线,再裁掉框外线;黑子不足时返回 None。"""
    pts = _black_centers(img, bbox)
    if len(pts) < 4:
        return None
    cx = [p[0] for p in pts]
    cy = [p[1] for p in pts]
    s0x = max(2.0, float(np.median(np.diff(xs))))
    s0y = max(2.0, float(np.median(np.diff(ys))))
    sx, sy = _estimate_spacing(cx, s0x), _estimate_spacing(cy, s0y)
    x, y, w, h = bbox
    nx = _lattice(cx, sx, x, x + w)
    ny = _lattice(cy, sy, y, y + h)
    dummy = np.zeros((len(ny), len(nx)), dtype=np.int8)
    _, nx, ny, *_ = trim_spurious_edges(dummy, nx, ny, bbox, (sx + sy) / 2, lo_frac=0.20)
    if len(nx) < 2 or len(ny) < 2:
        return None
    return nx, ny


def classify_at(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """在给定格线上重新分类棋子(与主流程相同的 CNN/回退/补检)。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    s = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    rr = int(np.ceil(0.6 * s)) + 2
    vx0 = max(0, int(np.floor(xs[0])) - rr)
    vy0 = max(0, int(np.floor(ys[0])) - rr)
    vx1 = min(img.shape[1], int(np.ceil(xs[-1])) + rr + 1)
    vy1 = min(img.shape[0], int(np.ceil(ys[-1])) + rr + 1)
    view = img[vy0:vy1, vx0:vx1]
    lx, ly = xs - vx0, ys - vy0
    if CLASSIFIER_OVERRIDE is not None:
        m = CLASSIFIER_OVERRIDE(view, lx, ly)
    else:
        m = classify_with_cnn(view, lx, ly)
        if m is None:
            m = classify_stones(view, lx, ly)
    cw = cross_bright_white(view, lx, ly)
    if cw is not None and cw.any():
        m = m.copy()
        m[(m == 0) & (cw == 2)] = 2
    return m


def recognize(img: np.ndarray, size_hint=None, debug_path: str | None = None,
              sizes: dict[int, tuple[int, int]] | None = None) -> dict:
    boxes = split_diagrams(img)
    if not boxes:
        raise ValueError("未检测到任何棋盘网格区域,请确认图片清晰且包含棋盘。")
    diagrams, debug_items, errors = [], [], []
    for idx, bbox in enumerate(boxes, 1):
        x, y, w, h = bbox
        # 外扩边距 ≥1.5 格:让"淡外圈线"的候选位置落在裁剪内(尺度化)
        pad = int(np.ceil(0.07 * max(w, h))) + 2
        cx0, cy0 = max(0, x - pad), max(0, y - pad)
        cx1, cy1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        crop = img[cy0:cy1, cx0:cx1]
        hint = sizes.get(idx) if sizes else size_hint
        region = (x - cx0, y - cy0, x - cx0 + w, y - cy0 + h)
        got = locate_grid(crop, hint, region)
        if got is None:
            errors.append(idx)
            diagrams.append({"index": idx, "bbox": list(bbox), "error": "网格拟合失败"})
            continue
        view, xs, ys, x0, y0 = got
        # 修剪 bbox 外的幻影线(后续再用整图证据补回真实淡线)
        abs_x, abs_y = cx0 + x0 + xs, cy0 + y0 + ys
        kx = (abs_x >= x - 3) & (abs_x <= x + w + 3)
        ky = (abs_y >= y - 3) & (abs_y <= y + h + 3)
        if kx.sum() >= 2 and ky.sum() >= 2:
            xs, ys = xs[kx], ys[ky]
        # 对齐搜索(在视图上,±1 格,按检出子数)
        sx = float(np.median(np.diff(xs)))
        sy = float(np.median(np.diff(ys)))
        best_cnt, bx, by = -1, xs, ys
        for dy in (0, -1, 1):
            for dx in (0, -1, 1):
                gx, gy = xs + dx * sx, ys + dy * sy
                cnt = int(np.count_nonzero(classify_stones(view, gx, gy)))
                if cnt > best_cnt:
                    best_cnt, bx, by = cnt, gx, gy
        # 绝对格点,随后用**整图** black-hat 证据补齐淡外圈线(不受 crop 限制)
        absx = cx0 + x0 + bx
        absy = cy0 + y0 + by
        s_v = (float(np.median(np.diff(absx))) + float(np.median(np.diff(absy)))) / 2
        mw = int(np.ceil(1.6 * s_v)) + 2
        wx0, wy0 = max(0, x - mw), max(0, y - mw)
        wx1, wy1 = min(img.shape[1], x + w + mw), min(img.shape[0], y + h + mw)
        dark_w = _dark_line_map(cv2.cvtColor(img[wy0:wy1, wx0:wx1], cv2.COLOR_BGR2GRAY), s_v)
        ax, ay = absx - wx0, absy - wy0
        limx0, limx1 = (x - EXT_LIM * s_v) - wx0, (x + w + EXT_LIM * s_v) - wx0
        limy0, limy1 = (y - EXT_LIM * s_v) - wy0, (y + h + EXT_LIM * s_v) - wy0
        while len(ax) < 19 and ax[0] - s_v >= limx0 and _line_dip(dark_w, ax[0] - s_v, ay, s_v, 0) > EXT_TH:
            ax = np.concatenate([[ax[0] - s_v], ax])
        while len(ax) < 19 and ax[-1] + s_v <= limx1 and _line_dip(dark_w, ax[-1] + s_v, ay, s_v, 0) > EXT_TH:
            ax = np.concatenate([ax, [ax[-1] + s_v]])
        while len(ay) < 19 and ay[0] - s_v >= limy0 and _line_dip(dark_w, ay[0] - s_v, ax, s_v, 1) > EXT_TH:
            ay = np.concatenate([[ay[0] - s_v], ay])
        while len(ay) < 19 and ay[-1] + s_v <= limy1 and _line_dip(dark_w, ay[-1] + s_v, ax, s_v, 1) > EXT_TH:
            ay = np.concatenate([ay, [ay[-1] + s_v]])
        absx, absy = ax + wx0, ay + wy0
        # 先按棋子中心定格子:修正双倍密度/漏线,再分类棋子
        stone_grid = stone_lattice_grid(img, [x, y, w, h], absx, absy, s_v)
        if stone_grid is not None:
            absx, absy = stone_grid
        # 按最终格点从整图重裁分类视图(保证覆盖所有格子)
        rr = int(np.ceil(0.6 * s_v)) + 2
        vx0, vy0 = max(0, int(np.floor(absx[0])) - rr), max(0, int(np.floor(absy[0])) - rr)
        vx1 = min(img.shape[1], int(np.ceil(absx[-1])) + rr + 1)
        vy1 = min(img.shape[0], int(np.ceil(absy[-1])) + rr + 1)
        view2 = img[vy0:vy1, vx0:vx1]
        xs2, ys2 = absx - vx0, absy - vy0
        if CLASSIFIER_OVERRIDE is not None:
            m = CLASSIFIER_OVERRIDE(view2, xs2, ys2)
        else:
            m = classify_with_cnn(view2, xs2, ys2)
            if m is None:
                m = classify_with_model(view2, xs2, ys2)
            if m is None:
                m = classify_stones(view2, xs2, ys2)
        cw = cross_bright_white(view2, xs2, ys2)
        if cw is not None and cw.any():
            m = m.copy()
            m[(m == 0) & (cw == 2)] = 2
        # 去掉框外/空白的首末行或列;棋子数明显偏少时按黑子中心重拟合
        initial_total = int(np.count_nonzero(m == 1) + np.count_nonzero(m == 2))
        m, tx, ty, *_ = trim_spurious_edges(
            m, absx, absy, [x, y, w, h], s_v, lo_frac=0.01
        )
        got2 = auto_align_grid(img, [x, y, w, h], absx, absy)
        if got2 is not None:
            nx, nyg = got2
            m2 = classify_at(img, nx, nyg)
            auto_total = int(np.count_nonzero(m2 == 1) + np.count_nonzero(m2 == 2))
            if initial_total == 0 or (
                auto_total >= initial_total + 5 and auto_total >= 1.5 * initial_total
            ):
                m, tx, ty = m2, nx, nyg
        entry = build_result(m, bbox)
        entry["index"] = idx
        entry["grid"] = [(tx - x).tolist(), (ty - y).tolist()]
        diagrams.append(entry)
        debug_items.append((bbox, tx, ty, m))
    if not debug_items:
        raise ValueError("所有棋图网格拟合失败,请用 --debug 查看或检查图片质量。")
    if debug_path:
        imwrite_unicode(debug_path, draw_debug(img, debug_items))
    return {"count": len(diagrams), "failed": errors, "diagrams": diagrams}


def recognize_file(path: str, size_hint=None, debug_path: str | None = None,
                   sizes: dict[int, tuple[int, int]] | None = None) -> dict:
    return recognize(imread_unicode(path), size_hint, debug_path, sizes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="围棋棋谱图片识别 → 真实坐标(支持整页多棋图)")
    ap.add_argument("image", help="棋盘图片路径(jpg/png/... 支持中文路径)")
    ap.add_argument("--size", type=int, default=None,
                    help="手动指定路数(默认自动;局部棋图横纵可不同)")
    ap.add_argument("--json", metavar="PATH", help="输出 JSON 结果")
    ap.add_argument("--sgf", metavar="PATH", help="输出 SGF(多图时写多个文件: name_1.sgf ...)")
    ap.add_argument("--debug", metavar="PATH", help="保存识别结果叠加图(排查用)")
    args = ap.parse_args(argv)

    try:
        result = recognize_file(args.image, args.size, args.debug)
    except ValueError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    print(f"共检测到 {result['count']} 个棋图" + (f",失败: {result['failed']}" if result["failed"] else ""))
    for d in result["diagrams"]:
        if "error" in d:
            print(f"\n===== 棋图 #{d['index']} ===== {d['error']}")
            continue
        nx, ny = d["size"]
        print(f"\n===== 棋图 #{d['index']}  {nx}×{ny} 路  黑{d['black_count']} 白{d['white_count']} =====")
        print(d["ascii"])
        print(f"黑子: {' '.join(d['black']) or '(无)'}")
        print(f"白子: {' '.join(d['white']) or '(无)'}")
        print(f"SGF: {d['sgf']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 已保存: {args.json}")
    if args.sgf:
        root, ext = os.path.splitext(args.sgf)
        ok = [d for d in result["diagrams"] if "sgf" in d]
        for d in ok:
            path = args.sgf if len(ok) == 1 else f"{root}_{d['index']}{ext}"
            with open(path, "w", encoding="utf-8") as f:
                f.write(d["sgf"] + "\n")
        print(f"SGF 已保存: {len(ok)} 个文件")
    if args.debug:
        print(f"调试叠加图已保存: {args.debug}")
    return 0


if __name__ == "__main__":
    sys.exit(main())