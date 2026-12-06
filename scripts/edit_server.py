#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地人工校准 Web 工具。

启动后在浏览器中:
1. 上传棋盘截图/棋书页(或拖拽图片),可加载已有修正 JSON;
2. 选择识别方案(小 CNN / 岭回归 / 环形阈值 / 对角线 / ResNet18 / 融合)并识别;
3. 点击交叉点修正 空/黑/白,可增删行/列、微调格线、自动对齐、重新分类;
4. 导出修正后的 JSON / SGF。

ResNet18 / 融合需要 torch,请用 .venv-torch/bin/python 启动本服务。

只用标准库 http.server + 现有 numpy/opencv 依赖,不额外安装 Web 框架。

运行:
    uv run python scripts/edit_server.py
    uv run python scripts/edit_server.py --port 8765 --no-browser
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import go_board_recognizer as gbr  # noqa: E402

EDITOR_HTML = Path(__file__).with_name("editor.html")
MODELS = ROOT / "models"
MAX_BODY = 64 * 1024 * 1024  # 64 MB
_CLASSIFIER_LOCK = threading.Lock()
_VISION = None


def decode_image(data_url: str) -> np.ndarray:
    if data_url.lstrip().startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url, validate=True)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片,请确认上传的是有效图片")
    return img


def _load_vision():
    global _VISION
    if _VISION is False:
        return None
    if _VISION is None:
        try:
            import torch
            from torch import nn
            from torchvision.models import ResNet18_Weights, resnet18

            sys.path.insert(0, str(ROOT / "training"))
            from train_vision import classify_vision

            net = resnet18(weights=ResNet18_Weights.DEFAULT)
            backbone = nn.Sequential(*list(net.children())[:-1], nn.Flatten()).eval()
            for p in backbone.parameters():
                p.requires_grad_(False)
            head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 3))
            head.load_state_dict(torch.load(MODELS / "vision_head.pt", map_location="cpu")["head"])
            head.eval()
            _VISION = (backbone, head, classify_vision)
        except Exception:
            _VISION = False
    return _VISION or None


def _ridge_fn():
    def fn(view, xs, ys):
        old = os.environ.get("GO_USE_MODEL")
        os.environ["GO_USE_MODEL"] = "1"
        try:
            m = gbr.classify_with_model(view, xs, ys)
        finally:
            if old is None:
                os.environ.pop("GO_USE_MODEL", None)
            else:
                os.environ["GO_USE_MODEL"] = old
        return m if m is not None else gbr.classify_stones(view, xs, ys)

    return fn


def _vision_fn():
    v = _load_vision()
    if v is None:
        raise ValueError("ResNet18 需要 torch 环境,请用 .venv-torch/bin/python 启动编辑服务")
    backbone, head, classify_vision = v
    return lambda view, xs, ys: classify_vision(backbone, head, view, xs, ys)


def _vote3_fn():
    v = _load_vision()
    if v is None:
        raise ValueError("三分类器融合需要 torch 环境,请用 .venv-torch/bin/python 启动编辑服务")
    backbone, head, classify_vision = v

    def fn(view, xs, ys):
        a = gbr.classify_with_cnn(view, xs, ys)
        if a is None:
            a = gbr.classify_stones(view, xs, ys)
        d = gbr.classify_diag(view, xs, ys)
        vv = classify_vision(backbone, head, view, xs, ys)
        return np.where((a == vv) | (a == d), a, np.where(vv == d, vv, a)).astype(np.int8)

    return fn


def _classifier_fn(mode: str | None):
    mode = (mode or "cnn").lower()
    if mode in ("", "cnn", "default"):
        return None
    if mode == "ridge":
        return _ridge_fn()
    if mode == "ring":
        return lambda view, xs, ys: gbr.classify_stones(view, xs, ys)
    if mode == "diag":
        return lambda view, xs, ys: gbr.classify_diag(view, xs, ys)
    if mode == "vision":
        return _vision_fn()
    if mode == "vote3":
        return _vote3_fn()
    raise ValueError(f"未知识别方案: {mode}")


@contextmanager
def use_classifier(mode: str | None):
    fn = _classifier_fn(mode)
    with _CLASSIFIER_LOCK:
        old = gbr.CLASSIFIER_OVERRIDE
        gbr.CLASSIFIER_OVERRIDE = fn
        try:
            yield
        finally:
            gbr.CLASSIFIER_OVERRIDE = old


def _crop_for_grid(
    img: np.ndarray, ax: np.ndarray, ay: np.ndarray, pad_frac: float = 0.35
) -> tuple[np.ndarray, int, int]:
    """裁出格线附近的小视图,用于线吸附;返回 (view, x偏移, y偏移)。"""
    s = (float(np.median(np.diff(ax))) + float(np.median(np.diff(ay)))) / 2
    pad = int(np.ceil(pad_frac * s)) + 2
    vx0 = max(0, int(np.floor(float(ax.min()))) - pad)
    vy0 = max(0, int(np.floor(float(ay.min()))) - pad)
    vx1 = min(img.shape[1], int(np.ceil(float(ax.max()))) + pad + 1)
    vy1 = min(img.shape[0], int(np.ceil(float(ay.max()))) + pad + 1)
    return img[vy0:vy1, vx0:vx1], vx0, vy0


def _refine_axis(profile: np.ndarray, pos: np.ndarray, s0: float) -> np.ndarray:
    """把规则格线吸附到 ±0.3 格内的实际线中心,再以最小二乘重拟合。

    只接受小幅修正(位移 ≤0.32 格、间距变化 ≤5%)且证据明显变好的结果,
    避免把格线吸附到棋子边缘或相邻题目上。
    """
    n = len(pos)
    if n < 3:
        return pos
    r = max(2, int(round(0.30 * s0)))
    idx, val = [], []
    for k, p in enumerate(pos):
        a = max(1, int(round(p)) - r)
        b = min(len(profile) - 2, int(round(p)) + r)
        if b <= a:
            continue
        seg = profile[a : b + 1]
        peak = a + int(np.argmax(seg))
        if profile[peak] >= max(2.0, 1.5 * float(np.median(seg))):
            idx.append(k)
            val.append(peak)
    if len(idx) < max(4, int(0.65 * n)):
        return pos

    t = np.asarray(idx, dtype=np.float64)
    y = np.asarray(val, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(np.vstack([np.ones_like(t), t]).T, y, rcond=None)
    cand = coef[0] + np.arange(n) * coef[1]

    def score(p: np.ndarray) -> float:
        ii = np.clip(np.round(p).astype(int), 1, len(profile) - 2)
        return float(sum(profile[i - 1 : i + 2].max() for i in ii))

    before = score(pos)
    after = score(cand)
    shift = abs(cand[0] - pos[0]) / s0
    scale = abs(coef[1] - s0) / s0
    if shift > 0.32 or scale > 0.05 or after < before * 1.04:
        return pos
    return cand


def refine_grid(view: np.ndarray, grid: list[list[float]]) -> list[list[float]]:
    """用实际线证据微调格线位置(只影响显示,不改变识别矩阵)。"""
    xs = np.asarray(grid[0], dtype=np.float64)
    ys = np.asarray(grid[1], dtype=np.float64)
    if len(xs) < 3 or len(ys) < 3:
        return grid
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    mask = gbr._line_mask(gray)
    h, w = gray.shape
    s0 = (float(np.median(np.diff(xs))) + float(np.median(np.diff(ys)))) / 2
    y0 = max(0, int(ys[0] - 0.3 * s0))
    y1 = min(h, int(ys[-1] + 0.3 * s0) + 1)
    x0 = max(0, int(xs[0] - 0.3 * s0))
    x1 = min(w, int(xs[-1] + 0.3 * s0) + 1)
    nx = _refine_axis(mask[y0:y1, :].sum(axis=0) / 255.0, xs, s0)
    ny = _refine_axis(mask[:, x0:x1].sum(axis=1) / 255.0, ys, s0)
    return [nx.tolist(), ny.tolist()]


def trim_spurious_edges(
    matrix: np.ndarray, xs: np.ndarray, ys: np.ndarray, bbox: list[int], s: float,
    lo_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """去掉落在识别框外、约 0.25~0.65 格处的首/末行或列。

    棋书页上相邻棋图/页边常留下一条线,识别时可能被当成外圈空行/空列;
    它位于棋盘 bbox 之外且距离约半格,界面里会表现为"多出一行/一列"。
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
    m = gbr.classify_with_cnn(view, lx, ly)
    if m is None:
        m = gbr.classify_stones(view, lx, ly)
    cw = gbr.cross_bright_white(view, lx, ly)
    if cw is not None and cw.any():
        m = m.copy()
        m[(m == 0) & (cw == 2)] = 2
    return m


def reclassify_payload(payload: dict) -> dict:
    img = decode_image(str(payload["image"]))
    xs = np.asarray(payload["grid"][0], dtype=np.float64)
    ys = np.asarray(payload["grid"][1], dtype=np.float64)
    with use_classifier(payload.get("classifier")):
        m = gbr.classify_at(img, xs, ys)
    return {
        "matrix": m.tolist(),
        "black_count": int(np.count_nonzero(m == 1)),
        "white_count": int(np.count_nonzero(m == 2)),
    }


def auto_align_payload(payload: dict) -> dict:
    img = decode_image(str(payload["image"]))
    bbox = [int(v) for v in payload["bbox"]]
    xs = np.asarray(payload["grid"][0], dtype=np.float64)
    ys = np.asarray(payload["grid"][1], dtype=np.float64)
    got = auto_align_grid(img, bbox, xs, ys)
    if got is None:
        raise ValueError("黑子不足,无法按石心自动对齐")
    nx, ny = got
    with use_classifier(payload.get("classifier")):
        m = gbr.classify_at(img, nx, ny)
    return {
        "grid": [nx.tolist(), ny.tolist()],
        "size": [int(len(nx)), int(len(ny))],
        "matrix": m.tolist(),
        "black_count": int(np.count_nonzero(m == 1)),
        "white_count": int(np.count_nonzero(m == 2)),
    }


def recognize_payload(payload: dict) -> dict:
    name = str(payload.get("name") or "board")
    hint = payload.get("size_hint")
    hint = None if hint in (None, "", 0, "0") else int(hint)
    img = decode_image(str(payload["image"]))
    with use_classifier(payload.get("classifier")):
        res = gbr.recognize(img, size_hint=hint)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("整页图片编码失败")
    page_img = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    diagrams = []
    for d in res["diagrams"]:
        if "matrix" not in d or "grid" not in d:
            diagrams.append({
                "index": d.get("index"),
                "bbox": d.get("bbox"),
                "error": d.get("error", "网格拟合失败"),
            })
            continue
        x, y, _, _ = d["bbox"]
        ax = x + np.asarray(d["grid"][0], dtype=np.float64)
        ay = y + np.asarray(d["grid"][1], dtype=np.float64)
        # 核心 recognize 已完成去外线/按石心重拟合;这里只做格线显示微调
        view, vx0, vy0 = _crop_for_grid(img, ax, ay)
        local = refine_grid(view, [ax - vx0, ay - vy0])
        xs = np.asarray(local[0]) + vx0
        ys = np.asarray(local[1]) + vy0
        matrix = np.asarray(d["matrix"], dtype=np.int8)
        diagrams.append({
            "index": d["index"],
            "bbox": d["bbox"],
            "size": [int(len(xs)), int(len(ys))],
            "matrix": matrix.tolist(),
            "grid": [xs.tolist(), ys.tolist()],  # 整页绝对坐标,前端按需裁图
            "black_count": int(np.count_nonzero(matrix == 1)),
            "white_count": int(np.count_nonzero(matrix == 2)),
        })

    return {
        "name": name,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "page_img": page_img,
        "count": res["count"],
        "failed": res.get("failed", []),
        "diagrams": diagrams,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "go-run-editor/1.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html", "/editor.html"):
            if not EDITOR_HTML.exists():
                self._send(500, b"editor.html missing", "text/plain; charset=utf-8")
                return
            self._send(200, EDITOR_HTML.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._json(200, {"ok": True})
        elif self.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        routes = {
            "/api/recognize": recognize_payload,
            "/api/reclassify": reclassify_payload,
            "/api/auto_align": auto_align_payload,
        }
        handler = routes.get(self.path)
        if handler is None:
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("请求体为空")
            if length > MAX_BODY:
                raise ValueError("图片过大(上限 64 MB)")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if "image" not in payload:
                raise ValueError("缺少 image 字段")
            result = handler(payload)
        except Exception as e:  # 返回给前端展示
            self._json(400, {"error": str(e)})
            return
        self._json(200, result)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="围棋棋谱人工校准 Web 工具")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址(默认仅本机)")
    ap.add_argument("--port", type=int, default=8765, help="端口(默认 8765)")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = ap.parse_args()

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        print(f"启动失败: {e}(端口 {args.port} 可能已被占用)", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{args.port}/"
    print(f"人工校准工具已启动: {url}")
    print("按 Ctrl+C 停止。")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
