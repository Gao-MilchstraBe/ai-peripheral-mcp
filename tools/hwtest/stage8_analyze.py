#!/usr/bin/env python3
"""第 8 阶段落点分析：在 region 原帧 PNG 里找红色十字中心与光标尖端。

用法：mcp_server/.venv/bin/python tools/hwtest/stage8_analyze.py --dir /tmp/s8/calib2
输出每点：期望像素、十字中心、光标尖端、两项误差（原生 1920×1080 像素）。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1920, 1080


def red_center(im: np.ndarray):
    """十字中心：取红像素最密的一行/一列（质心会被光标遮挡下半截竖线而偏上）。"""
    r, g, b = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    m = (r > 150) & (g < 90) & (b < 90)
    if m.sum() < 12:
        return None
    ys, xs = np.nonzero(m)
    rows = np.bincount(ys, minlength=im.shape[0]).astype(float)
    cols = np.bincount(xs, minlength=im.shape[1]).astype(float)
    cy = int(rows.argmax())
    cx = int(cols.argmax())
    # 以峰值行/列 ±1 的计数做加权，得到半像素级中心（十字线宽 2px）
    wy = rows[max(0, cy - 1):cy + 2]
    wx = cols[max(0, cx - 1):cx + 2]
    y0 = max(0, cy - 1)
    x0 = max(0, cx - 1)
    yy = (wy * np.arange(y0, y0 + len(wy))).sum() / wy.sum()
    xx = (wx * np.arange(x0, x0 + len(wx))).sum() / wx.sum()
    return float(xx), float(yy)


def components(mask: np.ndarray):
    """返回 [(ys, xs)] 连通块（4 邻接，纯 Python 栈）。"""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        ys, xs = [], []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append((np.array(ys), np.array(xs)))
    return out


def cursor_tip(im: np.ndarray, ex: float, ey: float):
    r, g, b = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    bright = (r > 150) & (g > 150) & (b > 150)
    h, w = bright.shape
    yy, xx = np.mgrid[0:h, 0:w]
    near = bright & (((xx - ex) ** 2 + (yy - ey) ** 2) < 100 ** 2)
    comps = components(near)
    if not comps:
        return None
    best = min(comps, key=lambda c: np.hypot(c[1].mean() - ex, c[0].mean() - ey))
    ys, xs = best
    if len(ys) < 3:
        return None
    top = ys.min()
    return float(xs[ys == top].mean()), int(top), int(len(ys))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    files = sorted(d.glob("pt_*.png")) + sorted(d.glob("corner_*.png"))
    rows = []
    for p in files:
        m = re.search(r"(\d+)_(\d+)\.png", p.name)
        nx, ny = int(m.group(1)), int(m.group(2))
        x1, y1 = max(0, nx - 60), max(0, ny - 60)
        ox, oy = x1 * W / 1000, y1 * H / 1000
        im = np.array(Image.open(p).convert("RGB")).astype(int)
        ex, ey = nx * W / 1000 - ox, ny * H / 1000 - oy
        rc = red_center(im)
        tip = cursor_tip(im, ex, ey)
        rec = {
            "file": p.name, "norm": [nx, ny],
            "exp_screen": [round(ex + ox, 1), round(ey + oy, 1)],
            "red_screen": [round(rc[0] + ox, 1), round(rc[1] + oy, 1)] if rc else None,
            "tip_screen": [round(tip[0] + ox, 1), round(tip[1] + oy, 1)] if tip else None,
            "px_count": tip[2] if tip else 0,
        }
        if tip:
            rec["err_exp"] = [round(tip[0] - ex, 1), round(tip[1] - ey, 1)]
            if rc:
                rec["err_red"] = [round(tip[0] - rc[0], 1), round(tip[1] - rc[1], 1)]
        rows.append(rec)

    for r in rows:
        line = f"{r['file']:18s} exp={r['exp_screen']} red={r['red_screen']} tip={r['tip_screen']}"
        if "err_exp" in r:
            line += f" err_exp={r['err_exp']} errorscreen={r['err_exp']}"
        if "err_red" in r:
            line += f" err_red={r['err_red']}"
        print(line)

    errs = [abs(v) for r in rows for v in r.get("err_exp", [])]
    if errs:
        print(f"\nmax|err_exp| = {max(errs):.1f} px, n={len(errs)//2} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
