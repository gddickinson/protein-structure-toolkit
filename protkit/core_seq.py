"""Single-sequence analysis: FASTA parsing, physico-chemical properties, hydropathy / transmembrane helices,
low-complexity and disorder estimates, and PROSITE-style motif search. Pure functions on strings and numpy arrays.
"""
from __future__ import annotations

import re

import numpy as np

from .seqdata import (AA, EXT_CYSTINE, EXT_W, EXT_Y, KYTE_DOOLITTLE, PKA_SETS, POSITIVE, RESIDUE_MASS, WATER)


# ----------------------------------------------------------------------------------------------- FASTA
def parse_fasta(text: str) -> list[tuple[str, str]]:
    """FASTA text -> [(name, sequence)]. Whitespace and digits inside sequences are dropped; '*' stops are removed.
    Text without any '>' header is read as one unnamed sequence."""
    recs, name, buf = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = line[1:].strip() or f"seq{len(recs) + 1}", []
        else:
            if name is None:
                name = "seq1"
            buf.append(re.sub(r"[\s\d*]", "", line).upper())
    if name is not None:
        recs.append((name, "".join(buf)))
    return [(n, s) for n, s in recs if s]


def to_fasta(records: list[tuple[str, str]], width: int = 60) -> str:
    out = []
    for n, s in records:
        out.append(f">{n}")
        out.extend(s[i:i + width] for i in range(0, len(s), width))
    return "\n".join(out) + "\n"


def clean(seq: str) -> str:
    """Upper case, gaps and non-letters removed."""
    return re.sub(r"[^A-Za-z]", "", seq).upper()


# ----------------------------------------------------------------------------------------------- properties
def composition(seq: str) -> dict[str, int]:
    seq = clean(seq)
    return {a: seq.count(a) for a in AA}


def molecular_weight(seq: str) -> float:
    """Average molecular mass in Da (sum of residue masses + one water). Unknown letters count as the mean residue."""
    seq = clean(seq)
    if not seq:
        return 0.0
    mean = float(np.mean(list(RESIDUE_MASS.values())))
    return sum(RESIDUE_MASS.get(c, mean) for c in seq) + WATER


def net_charge(seq: str, ph: float, pka_set: str = "EMBOSS") -> float:
    """Henderson-Hasselbalch net charge of the free chain at `ph`."""
    pk = PKA_SETS[pka_set]
    comp = composition(seq)
    counts = {"Nterm": 1, "Cterm": 1, **{k: comp[k] for k in ("K", "R", "H", "D", "E", "C", "Y")}}
    q = 0.0
    for k, n in counts.items():
        if n == 0:
            continue
        if k in POSITIVE:
            q += n / (1 + 10 ** (ph - pk[k]))
        else:
            q -= n / (1 + 10 ** (pk[k] - ph))
    return q


def isoelectric_point(seq: str, pka_set: str = "EMBOSS", tol: float = 1e-4) -> float:
    """pH where the net charge is zero (bisection on 0-14; the charge decreases monotonically with pH)."""
    lo, hi = 0.0, 14.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if net_charge(seq, mid, pka_set) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def extinction_coefficient(seq: str) -> tuple[float, float]:
    """(all Cys reduced, all Cys paired as cystines) at 280 nm, M^-1 cm^-1 (Pace et al. 1995)."""
    c = composition(seq)
    base = c["W"] * EXT_W + c["Y"] * EXT_Y
    return float(base), float(base + (c["C"] // 2) * EXT_CYSTINE)


def gravy(seq: str) -> float:
    """Grand average of hydropathy (mean Kyte-Doolittle value)."""
    v = [KYTE_DOOLITTLE[c] for c in clean(seq) if c in KYTE_DOOLITTLE]
    return float(np.mean(v)) if v else 0.0


# ----------------------------------------------------------------------------------------------- hydropathy / TM
def window_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Centred sliding mean (same length; edges use the shorter window that fits)."""
    values = np.asarray(values, float)
    n = len(values)
    if n == 0:
        return values
    w = max(1, min(int(window), n))
    c = np.concatenate([[0.0], np.cumsum(values)])
    half = w // 2
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(lo + w, 0, n)
    lo = np.clip(hi - w, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def hydropathy_profile(seq: str, window: int = 19, scale: dict = KYTE_DOOLITTLE) -> np.ndarray:
    v = np.array([scale.get(c, 0.0) for c in clean(seq)])
    return window_mean(v, window)


def segments(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Runs of True in a boolean array as half-open (start, end) index pairs, keeping runs >= min_len."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def predict_tm(seq: str, window: int = 19, threshold: float = 1.6, min_len: int = 15,
               max_len: int = 35) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Transmembrane helices = the union of all windows whose mean Kyte-Doolittle hydropathy exceeds `threshold`
    (a window centred on residue i covers i - w//2 .. i + w//2, so every residue of an above-threshold window is
    called). Segments shorter than `min_len` are dropped; segments longer than `max_len` are split into equal
    pieces (two helices joined by a short turn often merge). Returns ([(start, end)], profile)."""
    prof = hydropathy_profile(seq, window)
    n = len(prof)
    hot = np.zeros(n, bool)
    half = min(window, n) // 2
    for i in np.nonzero(prof > threshold)[0]:
        hot[max(0, i - half):min(n, i + half + 1)] = True
    out = []
    for s, e in segments(hot, min_len):
        k = max(1, round((e - s) / ((min_len + max_len) / 2))) if e - s > max_len else 1
        edges = np.linspace(s, e, k + 1).round().astype(int)
        out.extend((int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]))
    return out, prof


def segment_overlap_scores(pred: list[tuple[int, int]], true: list[tuple[int, int]], min_frac: float = 0.5):
    """Segment-level matching: a true segment is found when a predicted one covers >= min_frac of it (one-to-one).
    Returns (found, n_true, n_pred, mean |boundary shift| of matched pairs)."""
    used, shifts, found = set(), [], 0
    for ts, te in true:
        best, bj = 0, None
        for j, (ps, pe) in enumerate(pred):
            ov = max(0, min(te, pe) - max(ts, ps))
            if j not in used and ov > best:
                best, bj = ov, j
        if bj is not None and best >= min_frac * (te - ts):
            used.add(bj)
            found += 1
            shifts.append((abs(pred[bj][0] - ts) + abs(pred[bj][1] - te)) / 2)
    return found, len(true), len(pred), (float(np.mean(shifts)) if shifts else float("nan"))


def residue_f1(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    p, t = np.asarray(pred_mask, bool), np.asarray(true_mask, bool)
    tp = int((p & t).sum())
    den = int(p.sum() + t.sum())
    return 2 * tp / den if den else 1.0


def mask_from_segments(n: int, segs: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(n, bool)
    for s, e in segs:
        m[s:e] = True
    return m


# ----------------------------------------------------------------------------------------------- complexity / disorder
def local_entropy(seq: str, window: int = 12) -> np.ndarray:
    """Shannon entropy (bits) of the residue composition in a centred window (SEG's complexity measure, K2)."""
    seq = clean(seq)
    n = len(seq)
    out = np.zeros(n)
    half = window // 2
    for i in range(n):
        lo = max(0, min(i - half, n - window))
        w = seq[lo:lo + window]
        _, counts = np.unique(list(w), return_counts=True)
        p = counts / counts.sum()
        out[i] = float(-(p * np.log2(p)).sum())
    return out


def low_complexity(seq: str, window: int = 12, trigger: float = 2.2, extend: float = 2.5,
                   min_len: int = 8) -> tuple[list[tuple[int, int]], np.ndarray]:
    """SEG-like masking: seed where entropy <= trigger, then extend while entropy <= extend (two thresholds, as in
    Wootton & Federhen 1993). Returns ([(start, end)], entropy profile)."""
    h = local_entropy(seq, window)
    seeds = h <= trigger
    grown = seeds.copy()
    for s, e in segments(seeds):
        a, b = s, e
        while a > 0 and h[a - 1] <= extend:
            a -= 1
        while b < len(h) and h[b] <= extend:
            b += 1
        grown[a:b] = True
    return segments(grown, min_len), h


def charge_hydropathy(seq: str, window: int = 21) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uversky (2000) charge-hydropathy disorder estimate per residue.
    <H> = windowed Kyte-Doolittle rescaled to 0..1, <R> = |net charge| per residue in the window.
    Disordered when <H> < (<R> + 1.151) / 2.785. Returns (H, R, disorder score = boundary - H; > 0 means disordered)."""
    s = clean(seq)
    kd = np.array([(KYTE_DOOLITTLE.get(c, 0.0) + 4.5) / 9.0 for c in s])
    ch = np.array([1.0 if c in "KR" else -1.0 if c in "DE" else 0.0 for c in s])
    H = window_mean(kd, window)
    R = np.abs(window_mean(ch, window))
    return H, R, (R + 1.151) / 2.785 - H


# ----------------------------------------------------------------------------------------------- motifs
PROSITE_LIBRARY = {
    "PS00001 N-glycosylation site": "N-{P}-[ST]-{P}.",
    "PS00005 Protein kinase C phosphorylation site": "[ST]-x-[RK].",
    "PS00006 Casein kinase II phosphorylation site": "[ST]-x(2)-[DE].",
    "PS00017 ATP/GTP-binding P-loop (Walker A)": "[AG]-x(4)-G-K-[ST].",
    "K+ channel selectivity-filter signature (T-x-G-Y-G-D)": "T-x-G-[YF]-G-[DE].",
    "EF-hand calcium-binding loop (PS00018-like)":
        "D-x-[DNS]-{ILVFYW}-[DENSTG]-[DNQGHRK]-{GP}-[LIVMC]-[DENQSTAGC]-x(2)-[DE].",
}


def prosite_to_regex(pattern: str) -> str:
    """Convert PROSITE syntax (x, [..], {..}, (n) / (n,m), '-', < and > anchors) to a Python regex."""
    p = pattern.strip().rstrip(".").replace(" ", "")
    if not p:
        raise ValueError("empty pattern")
    out = []
    for el in p.split("-"):
        if not el:
            raise ValueError(f"bad PROSITE pattern {pattern!r}")
        pre = "^" if el.startswith("<") else ""
        post = "$" if el.endswith(">") else ""
        el = el.strip("<>")
        m = re.fullmatch(r"(x|[A-Z]|\[[A-Z]+\]|\{[A-Z]+\})(?:\((\d+)(?:,(\d+))?\))?", el, re.I)
        if not m:
            raise ValueError(f"cannot read pattern element {el!r} in {pattern!r}")
        core, lo, hi = m.groups()
        core = core.upper()
        tok = "." if core == "X" else (f"[^{core[1:-1]}]" if core.startswith("{") else core)
        rep = "" if lo is None else (f"{{{lo}}}" if hi is None else f"{{{lo},{hi}}}")
        out.append(pre + tok + rep + post)
    return "".join(out)


def find_motifs(seq: str, pattern: str, is_regex: bool = False) -> list[tuple[int, int, str]]:
    """All (overlapping) matches as (start, end, matched text), 0-based half-open."""
    rx = pattern if is_regex else prosite_to_regex(pattern)
    comp = re.compile(f"(?=({rx}))")
    return [(m.start(), m.start() + len(m.group(1)), m.group(1)) for m in comp.finditer(clean(seq)) if m.group(1)]


def expected_random_hits(pattern: str, length: int, freqs: dict[str, float] | None = None) -> float:
    """Expected matches of a fixed-length PROSITE pattern in a random sequence with the given composition."""
    from .seqdata import AA_INDEX, BACKGROUND
    f = freqs or {a: float(BACKGROUND[AA_INDEX[a]]) for a in AA}
    prob, span = 1.0, 0
    for el in pattern.strip().rstrip(".").split("-"):
        m = re.fullmatch(r"<?(x|[A-Z]|\[[A-Z]+\]|\{[A-Z]+\})(?:\((\d+)(?:,(\d+))?\))?>?", el, re.I)
        if not m:
            return float("nan")
        core, lo, _hi = m.groups()
        n = int(lo or 1)
        core = core.upper()
        if core == "X":
            p = 1.0
        elif core.startswith("["):
            p = sum(f.get(c, 0) for c in core[1:-1])
        elif core.startswith("{"):
            p = 1 - sum(f.get(c, 0) for c in core[1:-1])
        else:
            p = f.get(core, 0)
        prob *= p ** n
        span += n
    return max(0, length - span + 1) * prob
