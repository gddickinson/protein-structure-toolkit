"""Coordinate geometry: optimal superposition (Kabsch 1976), RMSD, iterative core superposition, TM-score
(Zhang & Skolnick 2004), radius of gyration and shape, backbone dihedrals, distance matrices, contacts, chain breaks.
"""
from __future__ import annotations

import numpy as np


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimising sum w |R p + t - q|^2 (P, Q: (n, 3)). Apply as P @ R.T + t."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    if len(P) != len(Q) or len(P) < 3:
        raise ValueError("superposition needs >= 3 matched points")
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    pc, qc = w @ P, w @ Q
    H = ((P - pc) * w[:, None]).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def transform(P: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(P) @ R.T + t


def rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    return float(np.sqrt(((np.asarray(P) - np.asarray(Q)) ** 2).sum(1).mean()))


def superpose(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """(RMSD after fit, moved P, R, t)."""
    R, t = kabsch(P, Q)
    Pm = transform(P, R, t)
    return rmsd(Pm, Q), Pm, R, t


def core_superpose(P: np.ndarray, Q: np.ndarray, cutoff: float = 2.0, max_iter: int = 30):
    """Iteratively refit on atoms deviating less than a threshold that shrinks from the 60th percentile of the
    deviations down to `cutoff` (rigid core, robust to a moved domain). Returns (core mask, moved P, R, t)."""
    core = np.ones(len(P), bool)
    for _ in range(max_iter):
        R, t = kabsch(P[core], Q[core])
        Pm = transform(P, R, t)
        dev = np.linalg.norm(Pm - Q, axis=1)
        thr = max(cutoff, float(np.percentile(dev[core], 60)))
        new = dev < thr
        if new.sum() < 3 or ((new == core).all() and thr == cutoff):
            break
        core = new
    final = dev < cutoff
    return (final if final.sum() >= 3 else core), Pm, R, t


def tm_d0(L: int) -> float:
    return max(1.24 * np.cbrt(max(L, 19) - 15) - 1.8, 0.5)


def tm_score(P: np.ndarray, Q: np.ndarray, L_ref: int | None = None, n_seeds: int = 6) -> tuple[float, np.ndarray]:
    """TM-score of matched CA sets (fixed residue correspondence), maximised over superpositions seeded from
    fragments and refined on residues within d0 (simplified TM-score search). Returns (score, best moved P)."""
    L = L_ref or len(Q)
    d0 = tm_d0(L)
    n = len(P)
    best, best_P = -1.0, P
    seeds = [np.arange(n)]
    for frag in (max(n // 2, 4), max(n // 4, 4), 8):
        for s in np.linspace(0, max(n - frag, 0), n_seeds).astype(int):
            seeds.append(np.arange(s, min(s + frag, n)))
    for idx in seeds:
        if len(idx) < 3:
            continue
        for _ in range(10):
            R, t = kabsch(P[idx], Q[idx])
            Pm = transform(P, R, t)
            d = np.linalg.norm(Pm - Q, axis=1)
            score = float((1 / (1 + (d / d0) ** 2)).sum() / L)
            if score > best:
                best, best_P = score, Pm
            new = np.nonzero(d < max(d0, 1.0) + 0.5)[0]
            if len(new) < 3 or (len(new) == len(idx) and (new == idx).all()):
                break
            idx = new
    return best, best_P


def rotation_angle(R: np.ndarray) -> float:
    """Rotation angle of a 3x3 rotation matrix, degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def radius_of_gyration(xyz: np.ndarray, masses: np.ndarray | None = None) -> float:
    xyz = np.asarray(xyz, float)
    m = np.ones(len(xyz)) if masses is None else np.asarray(masses, float)
    c = (m[:, None] * xyz).sum(0) / m.sum()
    return float(np.sqrt((m * ((xyz - c) ** 2).sum(1)).sum() / m.sum()))


def gyration_shape(xyz: np.ndarray) -> dict:
    """Principal radii of the gyration tensor, asphericity and relative shape anisotropy kappa^2 (0 sphere, 1 rod)."""
    X = np.asarray(xyz, float) - np.mean(xyz, 0)
    ev = np.sort(np.linalg.eigvalsh(X.T @ X / len(X)))[::-1]
    tr = ev.sum()
    k2 = 1.5 * (ev ** 2).sum() / tr ** 2 - 0.5 if tr > 0 else 0.0
    return {"principal_radii": np.sqrt(np.maximum(ev, 0)), "asphericity": float(ev[0] - 0.5 * (ev[1] + ev[2])),
            "kappa2": float(k2)}


def dihedral(p0, p1, p2, p3) -> np.ndarray:
    """Dihedral angle(s) in degrees for points (n, 3) each (IUPAC sign convention)."""
    p0, p1, p2, p3 = (np.atleast_2d(np.asarray(x, float)) for x in (p0, p1, p2, p3))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    x = (v * w).sum(1)
    y = (np.cross(b1n, v) * w).sum(1)
    return np.degrees(np.arctan2(y, x))


def backbone_dihedrals(N: np.ndarray, CA: np.ndarray, C: np.ndarray, break_dist: float = 2.0):
    """phi, psi, omega per residue (NaN at chain ends, missing atoms and chain breaks: C(i-1)-N(i) > break_dist)."""
    n = len(CA)
    phi, psi, omega = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if n < 2:
        return phi, psi, omega
    link = np.linalg.norm(N[1:] - C[:-1], axis=1) < break_dist
    with np.errstate(invalid="ignore"):
        phi[1:] = np.where(link, dihedral(C[:-1], N[1:], CA[1:], C[1:]), np.nan)
        psi[:-1] = np.where(link, dihedral(N[:-1], CA[:-1], C[:-1], N[1:]), np.nan)
        omega[1:] = np.where(link, dihedral(CA[:-1], C[:-1], N[1:], CA[1:]), np.nan)
    return phi, psi, omega


def rama_region(phi: float, psi: float) -> str:
    """Coarse Ramachandran region (boxes, not the probability contours of MolProbity)."""
    if np.isnan(phi) or np.isnan(psi):
        return "undefined"
    if -160 <= phi <= -20 and -120 <= psi <= 50:
        return "alpha-R"
    if (-180 <= phi <= -40) and (psi >= 50 or psi <= -150):
        return "beta / PPII"
    if 20 <= phi <= 120 and -60 <= psi <= 100:
        return "alpha-L"
    return "other"


def distance_matrix(xyz: np.ndarray) -> np.ndarray:
    X = np.asarray(xyz, float)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return d


def contacts(D: np.ndarray, cutoff: float = 8.0, min_sep: int = 6) -> set[tuple[int, int]]:
    i, j = np.nonzero(np.triu(np.nan_to_num(D, nan=np.inf) < cutoff, k=min_sep))
    return set(zip(i.tolist(), j.tolist()))


def contact_order(pairs: set[tuple[int, int]], L: int) -> float:
    """Relative contact order (Plaxco et al. 1998): mean sequence separation of contacts / L."""
    return float(np.mean([j - i for i, j in pairs]) / L) if pairs else 0.0


def chain_breaks(res: list[dict], CA: np.ndarray, max_ca: float = 4.2) -> list[tuple[int, int]]:
    """Consecutive residues (indices) in the same chain whose CA atoms are further apart than `max_ca` Å or whose
    residue numbers jump."""
    out = []
    for k in range(len(res) - 1):
        if res[k]["chain"] != res[k + 1]["chain"]:
            continue
        d = np.linalg.norm(CA[k + 1] - CA[k])
        if not np.isfinite(d) or d > max_ca or res[k + 1]["resseq"] - res[k]["resseq"] > 1:
            out.append((k, k + 1))
    return out


def principal_axis(xyz: np.ndarray) -> np.ndarray:
    X = np.asarray(xyz, float) - np.mean(xyz, 0)
    w, v = np.linalg.eigh(X.T @ X)
    return v[:, -1]
