"""Synthetic sequences with known answers.

- `membrane_protein()`  a six-TM, channel-like protein with planted TM segments, a pore-loop filter motif, other
                        PROSITE motifs, a poly-Q low-complexity stretch and charged disordered termini
- `evolve()`            a family evolved along a known tree from an ancestor: per-site rates and amino-acid
                        preferences, invariant motif sites, coevolving pairs (pair-state substitutions), indels;
                        returns the TRUE alignment (columns tracked through every indel), the tree and clades
- `family()`            16 sequences in 4 clades with indels (MSA, tree and identity-matrix demos)
- `coevolving_family()` ~400 sequences over the four-helix bundle, planted pairs = inter-helix contacts
- `amphipathic_protein()` a sequence with a designed amphipathic helix and a TM helix
"""
from __future__ import annotations

import numpy as np

from .core_tree import Node
from .seqdata import AA, BACKGROUND

POLAR = "KRDENQSTGHP"
TM_RES, TM_P = "LIVFAMGWCT", [.2, .16, .14, .11, .11, .07, .06, .05, .05, .05]
GLOBULAR = "ALVIFKEDRSTGNQLVYAILMW"
PAIR_TYPES = [[("K", "E"), ("E", "K"), ("R", "D"), ("D", "R"), ("K", "D"), ("R", "E")],
              [("F", "G"), ("G", "F"), ("L", "A"), ("A", "L"), ("W", "G"), ("I", "A"), ("A", "I")],
              [("Y", "S"), ("S", "Y"), ("F", "A"), ("A", "F"), ("L", "G"), ("G", "L")]]


def _rand(rng, alphabet, n, p=None):
    return "".join(rng.choice(list(alphabet), size=n, p=p))


def membrane_protein(seed: int = 0) -> tuple[str, dict]:
    """Returns (sequence, truth) with truth keys tm, low_complexity, disordered, motifs [(name, start, end)]."""
    rng = np.random.default_rng(seed)
    parts, truth = [], {"tm": [], "low_complexity": [], "disordered": [], "motifs": []}
    pos = 0

    def add(s, kind=None, name=None):
        nonlocal pos
        if kind:
            truth[kind].append((pos, pos + len(s)) if kind != "motifs" else (name, pos, pos + len(s)))
        parts.append(s)
        pos += len(s)
    nterm = "M" + _rand(rng, "EKPSDQTGNRA", 33, [.18, .16, .14, .12, .1, .08, .06, .05, .04, .04, .03])
    add(nterm, "disordered")
    add(_rand(rng, GLOBULAR, 14))
    loops = [9, 12, 8, 14, 0, 10]
    for k in range(6):
        tm = _rand(rng, "WY", 1) + _rand(rng, TM_RES, 19, TM_P) + _rand(rng, "WY", 1)
        add(tm, "tm")
        if k == 4:  # pore loop between TM5 and TM6: pore helix-ish then the selectivity filter
            add(_rand(rng, "SPDEN", 4) + "TAMTTVGYGD" + _rand(rng, "KPRSE", 4))
            truth["motifs"].append(("K+ channel selectivity-filter signature (T-x-G-Y-G-D)", pos - 10, pos - 4))
        elif k == 1:
            add("KSG")
            add("NIT", "motifs", "PS00001 N-glycosylation site")
            add(_rand(rng, "KRQESTG", loops[k] - 6))
        elif loops[k]:
            add("K" + _rand(rng, "KRQESTGDN", loops[k] - 2) + "R")
    add(_rand(rng, GLOBULAR, 12))
    add("GQTGSGKT", "motifs", "PS00017 ATP/GTP-binding P-loop (Walker A)")
    add(_rand(rng, GLOBULAR, 20))
    add("DKDGDGTITTKE", "motifs", "EF-hand calcium-binding loop (PS00018-like)")
    add(_rand(rng, GLOBULAR, 16))
    truth["disordered"].append((pos, pos + 19))  # poly-Q tracts are also disordered
    add("QQQQQQQQQQPQQQQQQQQ", "low_complexity")
    add(_rand(rng, GLOBULAR, 12))
    add(_rand(rng, "EKPSDQTGNRA", 30, [.18, .16, .14, .12, .1, .08, .06, .05, .04, .04, .03]), "disordered")
    return "".join(parts), truth


def amphipathic_protein(seed: int = 4) -> tuple[str, dict]:
    """Soluble segment + designed amphipathic helix (hydrophobic face at 0 deg) + TM helix + soluble tail."""
    rng = np.random.default_rng(seed)
    helix = "".join(rng.choice(list("LIFVLW")) if np.cos(np.radians(n * 100)) > 0.3 else rng.choice(list("KERQSK"))
                    for n in range(18))
    head = _rand(rng, "SGNDTKPEQAV", 25)
    mid = _rand(rng, "GSPNDTK", 10)
    tm = _rand(rng, TM_RES, 21, TM_P)
    tail = _rand(rng, "SGNDTKPEQAVR", 22)
    seq = head + helix + mid + tm + tail
    a = len(head)
    t = a + 18 + len(mid)
    return seq, {"amphipathic": [(a, a + 18)], "tm": [(t, t + 21)]}


# ----------------------------------------------------------------------------------------------- evolution
def balanced_tree(names: list[str], rng, lo: float = 0.05, hi: float = 0.3) -> Node:
    if len(names) == 1:
        return Node(names[0], float(rng.uniform(lo, hi)))
    k = len(names) // 2
    return Node("", float(rng.uniform(lo, hi)), [balanced_tree(names[:k], rng, lo, hi),
                                                  balanced_tree(names[k:], rng, lo, hi)])


def evolve(tree: Node, length: int, seed: int = 0, conserved: dict[int, str] | None = None,
           pairs: list[tuple[int, int]] | None = None, indel_rate: float = 0.0, concentration: float = 0.35,
           rate_shape: float = 1.0, protect: set[int] | None = None, pair_noise: float = 0.0):
    """Evolve along `tree` (branch lengths = expected substitutions per site at rate 1).

    Returns dict(names, seqs (unaligned), true_rows (aligned by tracked ancestral columns), prefs (L, 20) per
    ancestral site, rates (L,), conserved, pairs)."""
    rng = np.random.default_rng(seed)
    conserved = conserved or {}
    pairs = pairs or []
    protect = set(protect or set()) | set(conserved)
    for i, j in pairs:
        protect |= {i, j}
    prefs = rng.dirichlet(concentration * BACKGROUND * 20, size=length)
    rates = rng.gamma(rate_shape, 1 / rate_shape, size=length)
    for i, a in conserved.items():
        rates[i] = 0.0
        prefs[i] = 0.0
        prefs[i, AA.index(a)] = 1.0
    ptype = {p: PAIR_TYPES[k % len(PAIR_TYPES)] for k, p in enumerate(pairs)}
    for (i, j), allowed in ptype.items():
        for site, col in ((i, 0), (j, 1)):
            prefs[site] = 0.0
            for a in allowed:
                prefs[site, AA.index(a[col])] += 1 / len(allowed)
    partner = {i: (i, j) for i, j in pairs} | {j: (i, j) for i, j in pairs}
    root = [rng.choice(list(AA), p=prefs[i]) for i in range(length)]
    for (i, j), allowed in ptype.items():
        root[i], root[j] = allowed[rng.integers(len(allowed))]
    site_of = {float(i): i for i in range(length)}
    seqs = {}

    def mutate(seq, keys, b):
        seq, keys = list(seq), list(keys)
        for idx, k in enumerate(keys):
            s = site_of.get(k)
            if s is None:
                if rng.random() < 1 - np.exp(-b):
                    seq[idx] = rng.choice(list(AA), p=BACKGROUND)
                continue
            if s in partner:
                continue
            if rng.random() < 1 - np.exp(-rates[s] * b):
                seq[idx] = rng.choice(list(AA), p=prefs[s])
        where = {site_of.get(k): n for n, k in enumerate(keys)}
        for (i, j), allowed in ptype.items():
            if i in where and j in where and rng.random() < 1 - np.exp(-1.2 * b):
                if rng.random() < pair_noise:  # imperfect coupling: one partner changes on its own
                    seq[where[(i, j)[rng.integers(2)]]] = rng.choice(list(AA), p=BACKGROUND)
                else:
                    seq[where[i]], seq[where[j]] = allowed[rng.integers(len(allowed))]
        if indel_rate > 0:
            for _ in range(rng.poisson(indel_rate * b * len(seq))):
                n = int(rng.integers(1, 4))
                at = int(rng.integers(0, max(len(seq) - n, 1)))
                if any(site_of.get(k) in protect for k in keys[max(at - 1, 0):at + n + 1]):
                    continue
                if rng.random() < 0.5 and len(seq) > n + 10:
                    del seq[at:at + n], keys[at:at + n]
                else:
                    left = keys[at - 1] if at > 0 else -1.0
                    right = keys[at]
                    new = list(np.linspace(left, right, n + 2)[1:-1])
                    seq[at:at] = list(rng.choice(list(AA), size=n, p=BACKGROUND))
                    keys[at:at] = new
        return seq, keys

    def rec(node, seq, keys):
        seq, keys = mutate(seq, keys, node.length) if node.length else (seq, keys)
        if not node.children:
            seqs[node.name] = (seq, keys)
        for c in node.children:
            rec(c, seq, keys)
    rec(tree, root, [float(i) for i in range(length)])
    names = tree.leaves()
    allkeys = sorted({k for n in names for k in seqs[n][1]})
    col = {k: c for c, k in enumerate(allkeys)}
    rows = []
    for n in names:
        r = ["-"] * len(allkeys)
        for a, k in zip(*seqs[n]):
            r[col[k]] = a
        rows.append("".join(r))
    ancestral_col = np.array([col.get(float(i), -1) for i in range(length)])
    return {"names": names, "seqs": ["".join(seqs[n][0]) for n in names], "true_rows": rows, "prefs": prefs,
            "rates": rates, "conserved": conserved, "pairs": pairs, "ancestral_col": ancestral_col, "tree": tree}


def family(seed: int = 5, length: int = 120) -> dict:
    """16 sequences, 4 clades of 4 (names say the clade), invariant 'TVGYGD' filter motif + two Gly sites."""
    rng = np.random.default_rng(seed)
    clades = "ABCD"
    names = [f"{c}{k + 1}" for c in clades for k in range(4)]
    tree = balanced_tree(names, rng, 0.04, 0.16)
    tree.children[0].length = tree.children[1].length = 0.25
    for c in tree.children:
        for g in c.children:
            g.length = 0.3
    motif_at = 70
    conserved = {motif_at + k: a for k, a in enumerate("TVGYGD")} | {20: "G", 24: "G", 101: "W"}
    out = evolve(tree, length, seed, conserved=conserved, indel_rate=0.03)
    out["clade"] = {n: clades.index(n[0]) for n in names}
    out["motif_cols"] = [out["ancestral_col"][motif_at + k] for k in range(6)]
    return out


def coevolving_family(contacts: list[tuple[int, int]], length: int, n_seq: int = 400, n_pairs: int = 14,
                      seed: int = 7, pair_noise: float = 0.3) -> dict:
    """Large ungapped family for coevolution: pairs drawn from `contacts` with no residue used twice."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(contacts))
    used, pairs = set(), []
    for k in order:
        i, j = contacts[k]
        if i in used or j in used:
            continue
        pairs.append((int(i), int(j)))
        used |= {i, j}
        if len(pairs) == n_pairs:
            break
    tree = balanced_tree([f"s{k:03d}" for k in range(n_seq)], rng, 0.05, 0.22)
    cons = {int(i): "G" for i in rng.choice([x for x in range(length) if x not in used], 4, replace=False)}
    out = evolve(tree, length, seed, conserved=cons, pairs=sorted(pairs), pair_noise=pair_noise)
    return out
