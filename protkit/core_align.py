"""Pairwise and profile alignment with affine gaps (Gotoh 1982), vectorised over each row with numpy.

`gotoh(S, gap_open, gap_extend, local)` aligns two things given only their position-by-position score matrix S, so the
same code serves sequence-sequence (S from BLOSUM62) and profile-profile alignment (S = expected BLOSUM score of two
alignment columns). A gap of length k costs gap_open + (k - 1) * gap_extend.

Row trick: the horizontal-gap state E[i, j] = max_k<j (H0[i, k] - open - (j - k - 1) * extend) is a running maximum of
(H0[i, k] + k * extend), so a whole row needs only a cumulative max (np.maximum.accumulate) instead of a Python loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .seqdata import AA, BLOSUM62, blosum_lookup, encode

NEG = -1e9


def gotoh(S: np.ndarray, gap_open: float = 10.0, gap_extend: float = 0.5, local: bool = False):
    """Fill the DP matrices. Returns (score, path) where path is a list of (i, j) index pairs into the two inputs, with
    None for a gap. Global = Needleman-Wunsch (end gaps penalised); local = Smith-Waterman."""
    S = np.asarray(S, float)
    n, m = S.shape
    o, e = float(gap_open), float(gap_extend)
    if e > o:
        raise ValueError("gap extension must not exceed gap opening")
    H = np.zeros((n + 1, m + 1))
    H0 = np.zeros((n + 1, m + 1))
    E = np.full((n + 1, m + 1), NEG)
    F = np.full((n + 1, m + 1), NEG)
    ks = np.arange(m + 1) * e
    if not local:
        H[0, 1:] = -(o + np.arange(m) * e)
        H[1:, 0] = -(o + np.arange(n) * e)
        E[0, 1:] = H[0, 1:]
        F[1:, 0] = H[1:, 0]
    H0[0] = H[0]
    for i in range(1, n + 1):
        F[i, 1:] = np.maximum(H[i - 1, 1:] - o, F[i - 1, 1:] - e)
        row = np.maximum(H[i - 1, :-1] + S[i - 1], F[i, 1:])
        if local:
            row = np.maximum(row, 0.0)
        H0[i, 0] = H[i, 0]
        H0[i, 1:] = row
        cm = np.maximum.accumulate(H0[i] + ks)
        E[i, 1:] = np.maximum(cm[:-1] - o - (np.arange(1, m + 1) - 1) * e, E[i, 1:] if not local else NEG)
        if not local:
            E[i, 0] = NEG
        H[i] = np.maximum(H0[i], E[i])
        H[i, 0] = H0[i, 0]
    if local:
        i, j = np.unravel_index(int(np.argmax(H)), H.shape)
        score = float(H[i, j])
    else:
        i, j, score = n, m, float(H[n, m])
    path = []
    state = "H"
    close = np.isclose
    while i > 0 or j > 0:
        if local and state == "H" and H[i, j] <= 0:
            break
        if not local and (i == 0 or j == 0):
            path.extend([(None, jj) for jj in range(j - 1, -1, -1)] if i == 0 else
                        [(ii, None) for ii in range(i - 1, -1, -1)])
            break
        if state == "H":
            state = "E" if H[i, j] > H0[i, j] + 1e-9 else "H0"
        if state == "H0":
            if close(H0[i, j], H[i - 1, j - 1] + S[i - 1, j - 1]):
                path.append((i - 1, j - 1))
                i, j, state = i - 1, j - 1, "H"
            else:
                state = "F"
        elif state == "F":
            path.append((i - 1, None))
            state = "H" if close(F[i, j], H[i - 1, j] - o) else "F"
            i -= 1
        else:  # E
            path.append((None, j - 1))
            state = "H0" if close(E[i, j], H0[i, j - 1] - o) else "E"
            j -= 1
            if state == "H0" and j == 0 and not local:
                state = "H"
    return score, path[::-1]


@dataclass
class PairAlignment:
    a: str  # aligned strings with '-'
    b: str
    score: float
    start_a: int
    start_b: int

    def stats(self) -> dict:
        cols = [(x, y) for x, y in zip(self.a, self.b)]
        aligned = [(x, y) for x, y in cols if x != "-" and y != "-"]
        ident = sum(x == y for x, y in aligned)
        sim = sum(BLOSUM62[AA.index(x), AA.index(y)] > 0 for x, y in aligned if x in AA and y in AA)
        gaps = sum(x == "-" or y == "-" for x, y in cols)
        return {"length": len(cols), "aligned": len(aligned), "identity": ident / max(len(aligned), 1),
                "similarity": sim / max(len(aligned), 1), "gaps": gaps,
                "identity_shorter": ident / max(min(len(self.a.replace('-', '')), len(self.b.replace('-', ''))), 1)}


def align_pair(a: str, b: str, gap_open: float = 10.0, gap_extend: float = 0.5, local: bool = False) -> PairAlignment:
    """Align two protein sequences with BLOSUM62 and affine gaps."""
    if not a or not b:
        raise ValueError("both sequences must be non-empty")
    ia, ib = encode(a), encode(b)
    score, path = gotoh(blosum_lookup(ia, ib), gap_open, gap_extend, local)
    sa = "".join(a[i] if i is not None else "-" for i, _ in path)
    sb = "".join(b[j] if j is not None else "-" for _, j in path)
    first_a = next((i for i, _ in path if i is not None), 0)
    first_b = next((j for _, j in path if j is not None), 0)
    return PairAlignment(sa, sb, score, first_a, first_b)


def aligned_pairs(path_a: str, path_b: str, start_a: int = 0, start_b: int = 0) -> set[tuple[int, int]]:
    """Residue index pairs (i in a, j in b) placed in the same column of an alignment."""
    out, i, j = set(), start_a, start_b
    for x, y in zip(path_a, path_b):
        if x != "-" and y != "-":
            out.add((i, j))
        i += x != "-"
        j += y != "-"
    return out


# ----------------------------------------------------------------------------------------------- profiles
def profile(rows: list[str], weights: np.ndarray | None = None) -> np.ndarray:
    """(L, 21) column frequencies of an aligned block (20 amino acids + gap), optionally sequence-weighted."""
    from .seqdata import IDX21
    w = np.ones(len(rows)) if weights is None else np.asarray(weights, float)
    L = len(rows[0])
    P = np.zeros((L, 21))
    for r, wi in zip(rows, w):
        idx = np.array([IDX21.get(c, 20) for c in r])
        P[np.arange(L), idx] += wi
    return P / w.sum()


def profile_scores(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Expected BLOSUM62 score between every column of P and every column of Q (gaps score 0)."""
    return P[:, :20] @ BLOSUM62 @ Q[:, :20].T


def align_profiles(A: list[str], B: list[str], gap_open: float = 10.0, gap_extend: float = 0.5) -> list[str]:
    """Merge two aligned blocks into one alignment (global profile-profile alignment)."""
    _, path = gotoh(profile_scores(profile(A), profile(B)), gap_open, gap_extend, local=False)
    out = []
    for rows, k in ((A, 0), (B, 1)):
        for r in rows:
            out.append("".join(r[p[k]] if p[k] is not None else "-" for p in path))
    return out
