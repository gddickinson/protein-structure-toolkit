"""Pictures that need lines and labels (Pillow): 2-D projections of 3-D scenes (CA traces, spheres, points),
phylogenetic trees and helical wheels. Each returns a uint8 RGB array for Result.image (<= 512 px a side).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core_tree import Node, layout
from .render import lut
from .seqdata import EISENBERG

BG = (8, 11, 23)
INK = (220, 228, 245)
PLDDT_COLOURS = [(255, 125, 69), (255, 219, 19), (101, 203, 243), (0, 83, 214)]  # <50, 50-70, 70-90, >90


def plddt_colour(v: float) -> tuple[int, int, int]:
    return PLDDT_COLOURS[0 if v < 50 else 1 if v < 70 else 2 if v < 90 else 3]


def cmap_colours(values, cmap: str = "viridis", vmin=None, vmax=None) -> np.ndarray:
    v = np.asarray(values, float)
    lo = np.nanmin(v) if vmin is None else vmin
    hi = np.nanmax(v) if vmax is None else vmax
    idx = np.clip(np.nan_to_num((v - lo) / ((hi - lo) or 1), nan=0) * 255, 0, 255).astype(int)
    return lut(cmap)[idx]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def view_matrix(elev: float = 15.0, azim: float = 30.0) -> np.ndarray:
    a, e = np.radians(azim), np.radians(elev)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ Rz


def scene(traces=(), spheres=(), points=(), elev: float = 15.0, azim: float = 30.0, size: int = 440,
          title: str = "", ss: int = 2) -> np.ndarray:
    """traces: [(xyz (n,3) with NaN rows = breaks, colours (n,3) uint8)]; spheres: [(centre, radius Å, colour)];
    points: [(xyz (n,3), colour, pixel radius)]. Orthographic view; x right, z up after rotation; far = dimmer."""
    M = view_matrix(elev, azim)
    allp = [t[0] for t in traces] + [np.atleast_2d(s[0]) for s in spheres] + [p[0] for p in points]
    allp = np.concatenate([np.asarray(p, float) for p in allp if len(p)]) if allp else np.zeros((1, 3))
    allp = allp[np.isfinite(allp).all(1)]
    c = allp.mean(0) if len(allp) else np.zeros(3)
    P = (allp - c) @ M.T
    ext = max(np.abs(P[:, [0, 2]]).max() if len(P) else 1, 1) * 1.08
    S = size * ss
    scale = (S / 2 - 6 * ss) / ext
    dmin, dmax = (P[:, 1].min(), P[:, 1].max()) if len(P) else (0, 1)

    def proj(x):
        q = (np.asarray(x, float) - c) @ M.T
        return S / 2 + q[..., 0] * scale, S / 2 - q[..., 2] * scale, q[..., 1]

    def shade(col, depth):
        f = 1.0 - 0.55 * (depth - dmin) / ((dmax - dmin) or 1)
        return tuple(int(v * f + BG[i] * (1 - f)) for i, v in enumerate(col))
    items = []
    for xyz, cols in traces:
        X, Y, D = proj(xyz)
        for i in range(len(xyz) - 1):
            if np.isfinite([X[i], X[i + 1]]).all():
                items.append((max(D[i], D[i + 1]), "line", (X[i], Y[i], X[i + 1], Y[i + 1]), tuple(cols[i])))
    for xyz, col, rpx in points:
        X, Y, D = proj(np.atleast_2d(xyz))
        for x, y, d in zip(X, Y, D):
            items.append((d, "dot", (x, y, rpx * ss), tuple(col)))
    for cen, rad, col in spheres:
        X, Y, D = proj(np.atleast_2d(cen))
        items.append((D[0], "sphere", (X[0], Y[0], rad * scale), tuple(col)))
    im = Image.new("RGB", (S, S), BG)
    dr = ImageDraw.Draw(im)
    for depth, kind, g, col in sorted(items, key=lambda t: -t[0]):
        col = shade(col, depth)
        if kind == "line":
            dr.line(g, fill=col, width=3 * ss)
        elif kind == "dot":
            x, y, r = g
            dr.ellipse((x - r, y - r, x + r, y + r), fill=col)
        else:
            x, y, r = g
            dr.ellipse((x - r, y - r, x + r, y + r), outline=col, width=ss)
    if title:
        dr.text((8 * ss, 6 * ss), title, fill=INK, font=_font(15 * ss))
    return np.asarray(im.resize((size, size), Image.LANCZOS))


def trace_segments(xyz: np.ndarray, chain_ids, gaps: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Insert NaN rows between chains and at chain breaks so the trace is not drawn across them."""
    xyz = np.asarray(xyz, float)
    br = {a for a, _ in (gaps or [])}
    rows = []
    for i in range(len(xyz)):
        rows.append(xyz[i])
        if i + 1 < len(xyz) and (chain_ids[i] != chain_ids[i + 1] or i in br):
            rows.append(np.full(3, np.nan))
    return np.array(rows)


def expand_colours(cols: np.ndarray, chain_ids, gaps=None) -> np.ndarray:
    br = {a for a, _ in (gaps or [])}
    out = []
    for i in range(len(cols)):
        out.append(cols[i])
        if i + 1 < len(cols) and (chain_ids[i] != chain_ids[i + 1] or i in br):
            out.append(cols[i])
    return np.array(out, np.uint8)


def tree_image(tree: Node, width: int = 512, row: int = 28, clade_of: dict | None = None) -> np.ndarray:
    """Rectangular phylogram with leaf names and bootstrap support (%) at internal nodes."""
    pos, segs = layout(tree)
    leaves = tree.leaves()
    h = min(max(row * len(leaves) + 30, 120), 512)
    row = (h - 30) / max(len(leaves), 1)
    xmax = max([max(s[0], s[2]) for s in segs] + [1e-6])
    font = _font(16)
    label_w = max(font.getlength(n) for n in leaves) + 12 if leaves else 40
    sx = (width - label_w - 20) / xmax
    im = Image.new("RGB", (width, h), BG)
    dr = ImageDraw.Draw(im)
    palette = [(122, 168, 255), (255, 207, 61), (61, 255, 143), (255, 125, 160), (198, 212, 238), (255, 143, 107)]

    def P(x, y):
        return 10 + x * sx, 18 + y * row
    for x0, y0, x1, y1 in segs:
        dr.line((*P(x0, y0), *P(x1, y1)), fill=INK, width=2)

    def rec(nd):
        x, y = pos[id(nd)]
        if not nd.children:
            col = palette[clade_of.get(nd.name, 0) % len(palette)] if clade_of else INK
            dr.text((P(x, y)[0] + 5, P(x, y)[1] - 9), nd.name, fill=col, font=font)
        else:
            if nd.support is not None and nd is not tree:
                dr.text((P(x, y)[0] + 3, P(x, y)[1] - 17), f"{nd.support:.0f}", fill=(255, 207, 61), font=_font(13))
            for c in nd.children:
                rec(c)
    rec(tree)
    bar = 0.1 if xmax > 0.2 else 0.01
    dr.line((10, h - 8, 10 + bar * sx, h - 8), fill=INK, width=2)
    dr.text((14 + bar * sx, h - 17), f"{bar} subst./site", fill=INK, font=_font(13))
    return np.asarray(im)


def helical_wheel(seq: str, delta_deg: float = 100.0, size: int = 360, face_deg: float | None = None) -> np.ndarray:
    """Residues placed at n * delta around a circle (first 18 on the wheel), coloured by Eisenberg hydrophobicity
    (blue polar -> yellow hydrophobic); the arrow marks the hydrophobic-moment direction."""
    s = seq[:18]
    im = Image.new("RGB", (size, size), BG)
    dr = ImageDraw.Draw(im)
    c, R, r = size / 2, size * 0.36, size * 0.065
    font = _font(int(r * 1.1))
    cols = cmap_colours([EISENBERG.get(a, 0) for a in s] + [-2.53, 1.38], "viridis")[:-2]
    pts = []
    for n, a in enumerate(s):
        t = np.radians(n * delta_deg)
        pts.append((c + R * np.cos(t), c - R * np.sin(t)))
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dr.line((x0, y0, x1, y1), fill=(60, 70, 100), width=1)
    for n, ((x, y), a) in enumerate(zip(pts, s)):
        dr.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(v) for v in cols[n]), outline=INK)
        dr.text((x - font.getlength(a) / 2, y - r * 0.6), a, fill=(0, 0, 0), font=font)
    if face_deg is not None:
        t = np.radians(face_deg)
        dr.line((c, c, c + R * 0.7 * np.cos(t), c - R * 0.7 * np.sin(t)), fill=(255, 207, 61), width=3)
    return np.asarray(im)
