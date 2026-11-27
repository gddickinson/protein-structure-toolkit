"""Multiple alignment and alignment statistics: progressive MSA (pairwise distances -> UPGMA guide tree -> profile
merges, as in Feng & Doolittle 1987 / ClustalW), sum-of-pairs accuracy against a reference alignment, per-column
conservation (Shannon entropy; Jensen-Shannon divergence, Capra & Singh 2007), percent-identity matrices and
sequence weighting.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .core_align import align_pair, align_profiles
from .core_tree import upgma
from .seqdata import AA, BACKGROUND, IDX21


def kmer_distance(a: str, b: str, k: int = 3) -> float:
    """1 - shared k-mer fraction (fast alignment-free distance used for big inputs, as in MUSCLE's first stage)."""
    ca = Counter(a[i:i + k] for i in range(len(a) - k + 1))
    cb = Counter(b[i:i + k] for i in range(len(b) - k + 1))
    shared = sum((ca & cb).values())
    return 1.0 - shared / max(min(len(a), len(b)) - k + 1, 1)


def pairwise_distances(seqs: list[str], method: str = "alignment", gap_open: float = 10.0,
                       gap_extend: float = 0.5) -> np.ndarray:
    n = len(seqs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if method == "kmer":
                d = kmer_distance(seqs[i], seqs[j])
            else:
                d = 1.0 - align_pair(seqs[i], seqs[j], gap_open, gap_extend).stats()["identity"]
            D[i, j] = D[j, i] = d
    return D


def progressive_msa(seqs: list[str], gap_open: float = 10.0, gap_extend: float = 0.5, distance: str = "auto"
                    ) -> tuple[list[str], np.ndarray]:
    """Align all sequences; returns (aligned rows in input order, distance matrix used for the guide tree)."""
    seqs = [s.replace("-", "").upper() for s in seqs]
    if len(seqs) < 2:
        return list(seqs), np.zeros((len(seqs), len(seqs)))
    if any(not s for s in seqs):
        raise ValueError("empty sequence in input")
    method = ("kmer" if len(seqs) > 40 else "alignment") if distance == "auto" else distance
    D = pairwise_distances(seqs, method, gap_open, gap_extend)
    _, merges = upgma(D, [str(i) for i in range(len(seqs))])
    blocks = {i: ([s], [i]) for i, s in enumerate(seqs)}
    nxt = len(seqs)
    for a, b in merges:
        ra, ia = blocks.pop(a)
        rb, ib = blocks.pop(b)
        blocks[nxt] = (align_profiles(ra, rb, gap_open, gap_extend), ia + ib)
        nxt += 1
    rows, order = blocks[nxt - 1]
    out = [""] * len(seqs)
    for r, i in zip(rows, order):
        out[i] = r
    return drop_empty_columns(out), D


def drop_empty_columns(rows: list[str]) -> list[str]:
    if not rows:
        return rows
    keep = [j for j in range(len(rows[0])) if any(r[j] != "-" for r in rows)]
    return ["".join(r[j] for j in keep) for r in rows]


def residue_pairs(rows: list[str]) -> set[tuple[int, int, int, int]]:
    """Every pair of residues placed in the same column: (seq a, residue index in a, seq b, residue index in b)."""
    idx = []
    for r in rows:
        k, col = 0, []
        for c in r:
            col.append(k if c != "-" else -1)
            k += c != "-"
        idx.append(col)
    out = set()
    n = len(rows)
    for j in range(len(rows[0]) if rows else 0):
        present = [(s, idx[s][j]) for s in range(n) if idx[s][j] >= 0]
        for x in range(len(present)):
            for y in range(x + 1, len(present)):
                out.add(present[x] + present[y])
    return out


def sp_score(test: list[str], ref: list[str]) -> float:
    """Sum-of-pairs score (Thompson et al. 1999, BAliBASE): fraction of reference residue pairs reproduced."""
    r = residue_pairs(ref)
    return len(r & residue_pairs(test)) / max(len(r), 1)


def column_score(test: list[str], ref: list[str]) -> float:
    """Fraction of reference columns (with >= 2 residues) reproduced exactly in the test alignment."""
    def cols(rows):
        idx = [np.cumsum([c != "-" for c in r]) - 1 for r in rows]
        out = set()
        for j in range(len(rows[0])):
            key = tuple(int(idx[s][j]) if rows[s][j] != "-" else -1 for s in range(len(rows)))
            if sum(k >= 0 for k in key) >= 2:
                out.add(key)
        return out
    rc = cols(ref)
    return len(rc & cols(test)) / max(len(rc), 1)


# ----------------------------------------------------------------------------------------------- statistics
def onehot(rows: list[str]) -> np.ndarray:
    """(N, L) integer matrix in the 21-letter alphabet (gap and unknown letters = 20)."""
    return np.array([[IDX21.get(c, 20) for c in r.upper()] for r in rows], dtype=np.int16)


def sequence_weights(X: np.ndarray, identity: float = 0.8) -> np.ndarray:
    """Henikoff-style redundancy weights used in DCA: 1 / (number of sequences >= `identity` identical)."""
    N = len(X)
    if N == 0:
        return np.zeros(0)
    sim = np.zeros(N)
    for i in range(N):
        sim[i] = ((X == X[i]).mean(1) >= identity).sum()
    return 1.0 / sim


def column_freqs(X: np.ndarray, weights: np.ndarray | None = None, pseudo: float = 0.0) -> np.ndarray:
    """(L, 21) weighted column frequencies with an optional uniform pseudocount fraction."""
    w = np.ones(len(X)) if weights is None else weights
    L = X.shape[1]
    f = np.zeros((L, 21))
    for a in range(21):
        f[:, a] = ((X == a) * w[:, None]).sum(0)
    f /= w.sum()
    return (1 - pseudo) * f + pseudo / 21


def shannon_conservation(rows: list[str], weights: np.ndarray | None = None) -> np.ndarray:
    """1 - H/log2(20) per column (1 = invariant), computed over residues only and scaled by the non-gap fraction."""
    X = onehot(rows)
    f = column_freqs(X, weights)
    res = f[:, :20]
    occ = res.sum(1)
    p = res / np.maximum(occ[:, None], 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(p > 0, p * np.log2(p), 0), 1)
    return (1 - H / np.log2(20)) * occ


def js_conservation(rows: list[str], weights: np.ndarray | None = None, window: int = 3, lam: float = 0.5,
                    pseudo: float = 1e-6) -> np.ndarray:
    """Jensen-Shannon divergence of each column from the BLOSUM62 background (Capra & Singh 2007), gap-penalised,
    optionally mixed with the mean of neighbouring columns: score = (1 - lam) * own + lam * window mean."""
    X = onehot(rows)
    f = column_freqs(X, weights)
    occ = f[:, :20].sum(1)
    p = (f[:, :20] + pseudo) / (occ[:, None] + 20 * pseudo)
    q = BACKGROUND[None, :]
    r = 0.5 * (p + q)
    js = 0.5 * (p * np.log2(p / r)).sum(1) + 0.5 * (q * np.log2(q / r)).sum(1)
    js = js * occ
    if window > 0 and lam > 0:
        k = np.ones(2 * window + 1)
        k[window] = 0
        num = np.convolve(js, k, mode="same")
        den = np.convolve(np.ones_like(js), k, mode="same")
        js = (1 - lam) * js + lam * num / np.maximum(den, 1)
    return js


def identity_matrix(rows: list[str]) -> np.ndarray:
    """Percent identity over columns where both rows have residues."""
    from .core_tree import distance_matrix
    return 100.0 * (1.0 - distance_matrix(rows, method="p"))


def consensus(rows: list[str]) -> str:
    X = onehot(rows)
    f = column_freqs(X)
    return "".join(AA[a] if f[j, a] >= 0.5 else (AA[a].lower() if f[j, a] >= 0.3 else ".")
                   for j, a in enumerate(f[:, :20].argmax(1)))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (probability a positive outranks a negative; ties count half)."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
