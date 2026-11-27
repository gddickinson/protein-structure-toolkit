"""Channel pore radius profiles (HOLE-like; Smart et al. 1996) and grid-based pocket detection (LIGSITE-like
buriedness; Hendlich et al. 1997), on a Structure's atoms with element van der Waals radii.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.10, "P": 1.80, "SE": 1.90}
HYDROPHOBIC = set("AVLIMFWC")


def vdw_radii(elements) -> np.ndarray:
    return np.array([VDW.get(str(e).upper(), 1.8) for e in elements])


def symmetry_axis(xyz: np.ndarray) -> np.ndarray:
    """The principal axis whose moment differs most from the other two: the symmetry axis of a Cn oligomer, or the
    long axis of an elongated protein."""
    X = xyz - xyz.mean(0)
    w, v = np.linalg.eigh(X.T @ X)
    return v[:, 0] if (w[1] - w[0]) > (w[2] - w[1]) else v[:, 2]


def _basis(u):
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def pore_profile(xyz: np.ndarray, radii: np.ndarray, axis: np.ndarray | None = None, centre: np.ndarray | None = None,
                 step: float = 0.5, max_radius: float = 10.0, max_offset: float = 6.0):
    """Largest atom-free sphere in each plane perpendicular to the pore axis.

    For each slice the sphere centre c (restricted to that plane and to `max_offset` Å from the axis) maximises
    f(c) = min_i(|c - x_i| - r_i), found by Nelder-Mead from the axis point and from the previous slice's centre.
    Returns dict(s = positions along the axis, radius, centres (n, 3), axis, centre); radius is NaN where the sphere
    exceeds `max_radius` (outside the protein)."""
    xyz = np.asarray(xyz, float)
    if len(xyz) < 4:
        raise ValueError("need atoms to compute a pore profile")
    u = symmetry_axis(xyz) if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
    c0 = xyz.mean(0) if centre is None else np.asarray(centre, float)
    e1, e2 = _basis(u)
    proj = (xyz - c0) @ u
    s_vals = np.arange(proj.min(), proj.max() + step, step)
    tree = cKDTree(xyz)
    rmax = float(radii.max())
    k = min(24, len(xyz))

    def clearance(c):
        d, idx = tree.query(c, k=k)
        return float(np.min(d - radii[idx]))
    out_r, out_c, prev = [], [], np.zeros(2)
    for s in s_vals:
        base = c0 + s * u

        def neg(p, base=base):
            off = np.hypot(p[0], p[1])
            pen = 10 * (off - max_offset) if off > max_offset else 0.0
            return -clearance(base + p[0] * e1 + p[1] * e2) + pen
        best = None
        for start in (np.zeros(2), prev):
            r = minimize(neg, start, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.005, "maxiter": 200})
            if best is None or r.fun < best.fun:
                best = r
        rad = -best.fun
        c = base + best.x[0] * e1 + best.x[1] * e2
        if rad > max_radius - rmax:
            out_r.append(np.nan)
            prev = np.zeros(2)
        else:
            out_r.append(rad)
            prev = best.x
        out_c.append(c)
    return {"s": s_vals, "radius": np.array(out_r), "centres": np.array(out_c), "axis": u, "centre": c0}


def constrictions(s: np.ndarray, radius: np.ndarray, max_radius: float = 3.0, min_separation: float = 4.0):
    """Local minima of the profile below `max_radius`, keeping the narrowest within `min_separation` Å.
    Returns [(index, s, radius)] sorted by radius."""
    r = np.where(np.isfinite(radius), radius, np.inf)
    idx = [i for i in range(len(r)) if np.isfinite(r[i]) and r[i] <= max_radius
           and r[i] <= r[max(i - 1, 0)] and r[i] <= r[min(i + 1, len(r) - 1)]]
    idx.sort(key=lambda i: r[i])
    kept = []
    for i in idx:
        if all(abs(s[i] - s[j]) >= min_separation for j in kept):
            kept.append(i)
    return [(i, float(s[i]), float(r[i])) for i in kept]


def lining_atoms(xyz, radii, centre, radius, margin: float = 1.0) -> np.ndarray:
    """Indices of atoms touching the probe sphere (surface within `margin` Å)."""
    d = np.linalg.norm(xyz - centre, axis=1) - radii
    return np.nonzero(d <= radius + margin)[0]


WATER_RADIUS = 1.4


def classify_radius(r: float) -> str:
    """Short functional reading of a minimum pore radius (water ~1.4 Å; partly hydrated K+/Ca2+ need >~2-3 Å)."""
    if not np.isfinite(r):
        return "open (wider than the probe limit)"
    if r < 1.15:
        return "closed (narrower than water)"
    if r < 2.3:
        return "narrow (dewetted gate if hydrophobic)"
    return "open (hydrated ions fit)"


# ----------------------------------------------------------------------------------------------- pockets
def _lines():
    """The 13 lines through a grid point (26 neighbour directions in opposite pairs)."""
    out = []
    for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T:
        if (d != 0).any() and tuple(-d) not in [tuple(x) for x in out]:
            out.append(d)
    return np.array(out)


def _shift(a: np.ndarray, d) -> np.ndarray:
    """out[p] = a[p + d] (False outside)."""
    out = np.zeros_like(a)
    src = tuple(slice(max(k, 0), a.shape[i] + min(k, 0)) for i, k in enumerate(d))
    dst = tuple(slice(max(-k, 0), a.shape[i] + min(-k, 0)) for i, k in enumerate(d))
    out[dst] = a[src]
    return out


def find_pockets(xyz: np.ndarray, radii: np.ndarray, spacing: float = 1.0, probe: float = 1.4,
                 search: float = 10.0, min_buried: int = 9, min_points: int = 15):
    """Grid points that are free of atoms (further than r_vdw + probe from every atom centre) and enclosed by protein
    along at least `min_buried` of 13 lines (protein-solvent-protein events within `search` Å, LIGSITE), grouped
    into connected pockets. Returns (pockets sorted by volume, grid info)."""
    xyz = np.asarray(xyz, float)
    lo = xyz.min(0) - 4
    hi = xyz.max(0) + 4
    shape = np.ceil((hi - lo) / spacing).astype(int) + 1
    if np.prod(shape) > 4e6:
        raise ValueError("protein too large for this grid spacing: increase the spacing")
    g = np.stack(np.meshgrid(*[lo[i] + spacing * np.arange(shape[i]) for i in range(3)], indexing="ij"), -1)
    pts = g.reshape(-1, 3)
    tree = cKDTree(xyz)
    d, idx = tree.query(pts, k=min(8, len(xyz)))
    d = np.atleast_2d(d.T).T
    idx = np.atleast_2d(idx.T).T
    gap = (d - radii[idx]).min(1)
    occupied = (gap <= 0).reshape(shape)
    free = (gap > probe).reshape(shape)
    steps = int(round(search / spacing))
    buried = np.zeros(shape, np.int16)
    for line in _lines():
        hit_pos = np.zeros(shape, bool)
        hit_neg = np.zeros(shape, bool)
        for k in range(1, steps + 1):
            hit_pos |= _shift(occupied, line * k)
            hit_neg |= _shift(occupied, -line * k)
        buried += hit_pos & hit_neg
    mask = free & (buried >= min_buried)
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    pockets = []
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < min_points:
            continue
        p = g[sel]
        pockets.append({"points": p, "volume": float(sel.sum() * spacing ** 3), "centre": p.mean(0),
                        "buriedness": float(buried[sel].mean())})
    pockets.sort(key=lambda q: -q["volume"])
    return pockets, {"buried": buried, "free": free, "grid": g, "spacing": spacing}


def pocket_lining(pocket_points: np.ndarray, xyz: np.ndarray, radii: np.ndarray, margin: float = 2.0) -> np.ndarray:
    """Atom indices whose surface lies within `margin` Å of any pocket point."""
    tree = cKDTree(pocket_points)
    d, _ = tree.query(xyz)
    return np.nonzero(d - radii <= margin)[0]
