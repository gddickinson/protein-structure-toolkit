"""Coevolution from a multiple alignment: mutual information with the average product correction (Dunn et al. 2008)
and mean-field direct coupling analysis (mfDCA; Morcos et al. 2011), plus contact-precision scoring.

Both work in the 21-letter alphabet (20 amino acids + gap) with sequence reweighting at 80 % identity.
"""
from __future__ import annotations

import numpy as np

from .core_msa import onehot, sequence_weights

Q = 21


def _pair_freqs(X: np.ndarray, w: np.ndarray, lam: float):
    """Pseudocounted single-site (L, q) and pair (L, L, q, q) frequencies."""
    N, L = X.shape
    O = np.zeros((N, L * Q), np.float32)
    O[np.repeat(np.arange(N), L), (np.arange(L) * Q)[None, :].repeat(N, 0).ravel() + X.ravel()] = 1
    meff = w.sum()
    fi = (O * w[:, None]).sum(0).reshape(L, Q) / meff
    fij = ((O * w[:, None]).T @ O / meff).reshape(L, Q, L, Q).transpose(0, 2, 1, 3)
    fi = (1 - lam) * fi + lam / Q
    fij = (1 - lam) * fij + lam / Q ** 2
    idx = np.arange(L)
    fij[idx, idx] = 0
    for i in range(L):
        fij[i, i] = np.diag(fi[i])
    return fi, fij


def apc(S: np.ndarray) -> np.ndarray:
    """Average product correction: S_ij - mean_i * mean_j / mean (diagonal excluded); removes phylogeny/entropy
    background that affects every pair involving a column."""
    S = np.array(S, float)
    L = len(S)
    np.fill_diagonal(S, 0)
    if L < 3:
        return S
    m = S.sum(1) / (L - 1)
    mean = S.sum() / (L * (L - 1))
    out = S - np.outer(m, m) / (mean if mean else 1)
    np.fill_diagonal(out, 0)
    return out


def mutual_information(X: np.ndarray, w: np.ndarray, lam: float = 0.01) -> np.ndarray:
    fi, fij = _pair_freqs(X, w, lam)
    L = len(fi)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = fij / (fi[:, None, :, None] * fi[None, :, None, :])
        mi = np.nansum(np.where(fij > 0, fij * np.log(ratio), 0), axis=(2, 3))
    mi[np.arange(L), np.arange(L)] = 0
    return mi


def mfdca(X: np.ndarray, w: np.ndarray, lam: float = 0.5) -> np.ndarray:
    """Frobenius norm of zero-sum-gauge mean-field couplings J = -C^-1 (gap state excluded from the norm)."""
    fi, fij = _pair_freqs(X, w, lam)
    L = len(fi)
    C = (fij - fi[:, None, :, None] * fi[None, :, None, :])[:, :, :Q - 1, :Q - 1]
    C = C.transpose(0, 2, 1, 3).reshape(L * (Q - 1), L * (Q - 1))
    J = -np.linalg.inv(C + 1e-6 * np.eye(len(C)))
    J = J.reshape(L, Q - 1, L, Q - 1).transpose(0, 2, 1, 3)
    full = np.zeros((L, L, Q, Q))
    full[:, :, :Q - 1, :Q - 1] = J
    full = full - full.mean(2, keepdims=True) - full.mean(3, keepdims=True) + full.mean((2, 3), keepdims=True)
    fn = np.sqrt((full[:, :, :Q - 1, :Q - 1] ** 2).sum((2, 3)))
    fn[np.arange(L), np.arange(L)] = 0
    return fn


def coevolution(rows: list[str], method: str = "mfdca", identity: float = 0.8, lam: float | None = None
                ) -> tuple[np.ndarray, float]:
    """APC-corrected coupling scores (L, L) and the effective number of sequences."""
    if len(rows) < 2:
        raise ValueError("need an alignment of at least 2 sequences (hundreds for useful coevolution)")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("rows have different lengths: input must be aligned")
    X = onehot(rows).astype(int)
    w = sequence_weights(X, identity)
    if method == "mi":
        S = mutual_information(X, w, 0.01 if lam is None else lam)
    else:
        S = mfdca(X, w, 0.5 if lam is None else lam)
    return apc(S), float(w.sum())


def top_pairs(S: np.ndarray, n: int, min_sep: int = 6) -> list[tuple[int, int, float]]:
    L = len(S)
    i, j = np.triu_indices(L, k=min_sep)
    order = np.argsort(-S[i, j])[:n]
    return [(int(i[k]), int(j[k]), float(S[i[k], j[k]])) for k in order]


def precision(pairs: list[tuple[int, int, float]], true: set[tuple[int, int]]) -> float:
    if not pairs:
        return float("nan")
    return sum((min(a, b), max(a, b)) in true for a, b, _ in pairs) / len(pairs)
