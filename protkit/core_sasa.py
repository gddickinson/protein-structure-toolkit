"""Solvent-accessible surface area by the Shrake & Rupley (1973) dot method.

Each atom is a sphere of radius r_vdw + probe; a dot on that sphere is accessible when it lies outside every other
expanded sphere. SASA_i = 4 pi (r_i + probe)^2 x (accessible dots / all dots). Dots are spread evenly with a
Fibonacci (golden-spiral) lattice.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def sphere_points(n: int = 96) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def shrake_rupley(xyz: np.ndarray, radii: np.ndarray, probe: float = 1.4, n_points: int = 96) -> np.ndarray:
    """Per-atom SASA in Å^2."""
    xyz = np.asarray(xyz, float)
    if len(xyz) == 0:
        return np.zeros(0)
    R = np.asarray(radii, float) + probe
    dots = sphere_points(n_points)
    tree = cKDTree(xyz)
    neigh = tree.query_ball_point(xyz, R + R.max())
    out = np.zeros(len(xyz))
    for i in range(len(xyz)):
        nb = [j for j in neigh[i] if j != i]
        pts = xyz[i] + R[i] * dots
        if nb:
            d2 = ((pts[:, None, :] - xyz[nb][None, :, :]) ** 2).sum(-1)
            free = (d2 >= R[nb][None, :] ** 2).all(1)
        else:
            free = np.ones(len(pts), bool)
        out[i] = 4 * np.pi * R[i] ** 2 * free.mean()
    return out


def residue_sasa(xyz, radii, residues: list[dict], probe: float = 1.4, n_points: int = 96):
    """(SASA per residue in the structure, SASA of the same atoms with the residue alone, relative exposure)."""
    atom = shrake_rupley(xyz, radii, probe, n_points)
    tot, iso = np.zeros(len(residues)), np.zeros(len(residues))
    for k, r in enumerate(residues):
        idx = list(r["atoms"].values())
        tot[k] = atom[idx].sum()
        iso[k] = shrake_rupley(xyz[idx], radii[idx], probe, n_points).sum()
    return tot, iso, np.divide(tot, iso, out=np.zeros_like(tot), where=iso > 0)


def two_sphere_sasa(r1: float, r2: float, d: float, probe: float = 1.4) -> float:
    """Exact SASA of two spheres (radii + probe) at centre distance d: total area minus the two buried caps."""
    a, b = r1 + probe, r2 + probe
    if d >= a + b:
        return 4 * np.pi * (a * a + b * b)
    h1 = a - (d * d + a * a - b * b) / (2 * d)  # cap height on sphere 1 inside sphere 2
    h2 = b - (d * d + b * b - a * a) / (2 * d)
    return 4 * np.pi * (a * a + b * b) - 2 * np.pi * (a * h1 + b * h2)
