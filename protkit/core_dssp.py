"""Simplified DSSP (Kabsch & Sander 1983): backbone hydrogen bonds from the electrostatic energy model, then helices
from repeated i -> i+n turns and strands from bridge patterns.

What is kept: the energy E = 0.084 * 332 * (1/rON + 1/rCH - 1/rOH - 1/rCN) kcal/mol with an H-bond when E < -0.5;
amide H placed 1.0 Å from N opposite the previous C=O; H (alpha, two consecutive 4-turns), G (3-10, two consecutive
3-turns), E (ladder of >= 2 bridges), B (isolated bridge), T (turn). What is simplified: no pi-helices, no beta-bulge
merging, no bend (S) class, helix priority H > E/B > G > T.
"""
from __future__ import annotations

import numpy as np

Q3 = {"H": "H", "G": "H", "I": "H", "E": "E", "B": "E"}


def amide_h(N: np.ndarray, C: np.ndarray, O: np.ndarray, linked: np.ndarray) -> np.ndarray:
    """H on residue i from N_i and the previous residue's C=O direction; NaN where there is no predecessor."""
    H = np.full_like(N, np.nan)
    v = C[:-1] - O[:-1]
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    H[1:] = N[1:] + v
    H[1:][~linked] = np.nan
    return H


def hbond_energy(N, H, C, O) -> np.ndarray:
    """E[i, j]: energy of C=O(i) ... H-N(j), kcal/mol (NaN-safe; missing donors give 0)."""
    def d(a, b):
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        E = 0.084 * 332 * (1 / d(O, N) + 1 / d(C, H) - 1 / d(O, H) - 1 / d(C, N))
    E = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(E, 0)
    return np.maximum(E, -9.9)


def assign(N, CA, C, O, aa: str | None = None, chain_ids=None, cutoff: float = -0.5) -> tuple[str, np.ndarray]:
    """Per-residue DSSP-like letters and the H-bond matrix (bool [acceptor CO i, donor NH j])."""
    n = len(CA)
    if n == 0:
        return "", np.zeros((0, 0), bool)
    linked = np.linalg.norm(N[1:] - C[:-1], axis=1) < 2.5
    if chain_ids is not None:
        ch = np.asarray(chain_ids)
        linked &= ch[1:] == ch[:-1]
    H = amide_h(N, C, O, linked)
    if aa is not None:
        H[np.array([a == "P" for a in aa])] = np.nan
    E = hbond_energy(N, H, C, O)
    hb = E < cutoff
    idx = np.arange(n)
    hb[np.abs(idx[:, None] - idx[None, :]) < 2] = False
    ss = np.array(["-"] * n)

    def turns(k):
        t = np.zeros(n, bool)
        t[: n - k] = hb[idx[: n - k], idx[: n - k] + k]
        return t
    t3, t4 = turns(3), turns(4)
    for k, t in ((3, t3), (4, t4)):
        for i in np.nonzero(t)[0]:
            for j in range(i + 1, min(i + k, n)):
                if ss[j] == "-":
                    ss[j] = "T"
    gmask = np.zeros(n, bool)
    for i in range(1, n):
        if t3[i - 1] and t3[i]:
            gmask[i:i + 3] = True
    ss[gmask] = "G"
    bridge = np.zeros(n, bool)
    partner = [set() for _ in range(n)]
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            if abs(i - j) < 3:
                continue
            par = (hb[i - 1, j] and hb[j, i + 1]) or (hb[j - 1, i] and hb[i, j + 1])
            anti = (hb[i, j] and hb[j, i]) or (hb[i - 1, j + 1] and hb[j - 1, i + 1])
            if par or anti:
                bridge[i] = True
                partner[i].add(j)
    for i in np.nonzero(bridge)[0]:
        ladder = (i > 0 and bridge[i - 1] and any(abs(p - q) == 1 for p in partner[i] for q in partner[i - 1])) or \
                 (i < n - 1 and bridge[i + 1] and any(abs(p - q) == 1 for p in partner[i] for q in partner[i + 1]))
        ss[i] = "E" if ladder else "B"
    hmask = np.zeros(n, bool)
    for i in range(1, n):
        if t4[i - 1] and t4[i]:
            hmask[i:i + 4] = True
    ss[hmask] = "H"
    return "".join(ss), hb


def to_q3(ss: str) -> str:
    return "".join(Q3.get(c, "C") for c in ss)


def q3_accuracy(pred: str, true: str) -> float:
    pairs = [(a, b) for a, b in zip(pred, true) if b != "?"]
    return sum(a == b for a, b in pairs) / max(len(pairs), 1)


def ss_segments(ss: str) -> list[tuple[str, int, int]]:
    """Runs of the same letter: (letter, start, end) half-open."""
    out, s = [], 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[s]:
            out.append((ss[s], s, i))
            s = i
    return out
