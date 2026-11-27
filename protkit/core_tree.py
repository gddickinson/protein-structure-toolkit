"""Trees from distance matrices: neighbour joining (Saitou & Nei 1987), UPGMA, bipartitions (splits), Robinson-Foulds
distance, Newick output and column-bootstrap support (Felsenstein 1985). Distances: p-distance or Kimura's protein
correction d = -ln(1 - p - 0.2 p^2) (Kimura 1983).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    name: str = ""
    length: float = 0.0
    children: list = field(default_factory=list)
    support: float | None = None

    def leaves(self) -> list[str]:
        if not self.children:
            return [self.name]
        out = []
        for c in self.children:
            out.extend(c.leaves())
        return out

    def internal(self) -> list[Node]:
        out = []
        for c in self.children:
            if c.children:
                out.append(c)
                out.extend(c.internal())
        return out


def newick(node: Node, digits: int = 4) -> str:
    def rec(n: Node) -> str:
        if not n.children:
            s = n.name.replace(" ", "_")
        else:
            s = "(" + ",".join(rec(c) for c in n.children) + ")"
            if n.support is not None:
                s += f"{n.support:.0f}"
        return s + (f":{max(n.length, 0):.{digits}f}" if n is not node else "")
    return rec(node) + ";"


def neighbour_joining(D: np.ndarray, names: list[str]) -> Node:
    """Neighbour-joining tree from a symmetric distance matrix. Negative branch lengths are set to 0."""
    D = np.array(D, float)
    n = len(names)
    if n < 2:
        return Node(children=[Node(names[0])]) if n else Node()
    nodes = [Node(nm) for nm in names]
    if n == 2:
        nodes[0].length = nodes[1].length = D[0, 1] / 2
        return Node(children=nodes)
    active = list(range(n))
    while len(active) > 3:
        k = len(active)
        sub = D[np.ix_(active, active)]
        r = sub.sum(1)
        Q = (k - 2) * sub - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        a, b = np.unravel_index(int(np.argmin(Q)), Q.shape)
        ia, ib = active[a], active[b]
        la = 0.5 * sub[a, b] + (r[a] - r[b]) / (2 * (k - 2))
        lb = sub[a, b] - la
        nodes[ia].length, nodes[ib].length = max(la, 0.0), max(lb, 0.0)
        new = Node(children=[nodes[ia], nodes[ib]])
        du = 0.5 * (D[ia] + D[ib] - D[ia, ib])
        D = np.pad(D, ((0, 1), (0, 1)))
        D[-1, :-1] = D[:-1, -1] = du
        nodes.append(new)
        active = [x for x in active if x not in (ia, ib)] + [len(nodes) - 1]
    i, j, k = active
    li = 0.5 * (D[i, j] + D[i, k] - D[j, k])
    lj = D[i, j] - li
    lk = D[i, k] - li
    for idx, ln in ((i, li), (j, lj), (k, lk)):
        nodes[idx].length = max(ln, 0.0)
    return Node(children=[nodes[i], nodes[j], nodes[k]])


def upgma(D: np.ndarray, names: list[str]) -> tuple[Node, list[tuple[int, int]]]:
    """UPGMA tree plus the merge order as pairs of cluster ids (leaves 0..n-1, new clusters n, n+1, ...)."""
    D = np.array(D, float)
    n = len(names)
    nodes = {i: Node(nm) for i, nm in enumerate(names)}
    size = {i: 1 for i in range(n)}
    height = {i: 0.0 for i in range(n)}
    dist = {(i, j): D[i, j] for i in range(n) for j in range(i + 1, n)}
    active, merges, nxt = set(range(n)), [], n
    while len(active) > 1:
        (i, j), d = min(((k, v) for k, v in dist.items() if k[0] in active and k[1] in active), key=lambda kv: kv[1])
        h = d / 2
        nodes[i].length, nodes[j].length = max(h - height[i], 0), max(h - height[j], 0)
        nodes[nxt] = Node(children=[nodes[i], nodes[j]])
        size[nxt], height[nxt] = size[i] + size[j], h
        for k in active - {i, j}:
            dik = dist[(min(i, k), max(i, k))]
            djk = dist[(min(j, k), max(j, k))]
            dist[(k, nxt)] = (size[i] * dik + size[j] * djk) / (size[i] + size[j])
        active -= {i, j}
        active.add(nxt)
        merges.append((i, j))
        nxt += 1
    return nodes[nxt - 1] if n > 1 else nodes[0], merges


def splits(tree: Node) -> set[frozenset]:
    """Non-trivial bipartitions, each stored as the side NOT containing the alphabetically first leaf."""
    allv = frozenset(tree.leaves())
    ref = min(allv)
    out = set()
    for nd in tree.internal():
        s = frozenset(nd.leaves())
        if 2 <= len(s) <= len(allv) - 2:
            out.add(s if ref not in s else allv - s)
    return out


def robinson_foulds(t1: Node, t2: Node) -> tuple[int, int]:
    """(RF distance, maximum possible) on unrooted splits."""
    a, b = splits(t1), splits(t2)
    return len(a ^ b), len(a) + len(b)


def p_distance(a: str, b: str) -> tuple[float, int]:
    """Fraction of differing sites over columns where neither row has a gap; returns (p, n compared)."""
    pairs = [(x, y) for x, y in zip(a, b) if x != "-" and y != "-"]
    if not pairs:
        return 1.0, 0
    return sum(x != y for x, y in pairs) / len(pairs), len(pairs)


def kimura(p: float, cap: float = 5.0) -> float:
    q = 1 - p - 0.2 * p * p
    return cap if q <= 0 else min(-np.log(q), cap)


def distance_matrix(rows: list[str], method: str = "kimura") -> np.ndarray:
    n = len(rows)
    arr = np.array([list(r) for r in rows])
    D = np.zeros((n, n))
    gap = arr == "-"
    for i in range(n):
        ok = ~gap[i] & ~gap
        diff = (arr != arr[i]) & ok
        nok = ok.sum(1)
        p = np.where(nok > 0, diff.sum(1) / np.maximum(nok, 1), 1.0)
        D[i] = [kimura(x) for x in p] if method == "kimura" else p
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return D


def bootstrap(rows: list[str], names: list[str], n_boot: int = 100, method: str = "kimura", seed: int = 0
              ) -> tuple[Node, dict]:
    """NJ tree on the full alignment, annotated with the % of column-resampled replicates containing each split."""
    tree = neighbour_joining(distance_matrix(rows, method), names)
    ref = splits(tree)
    counts = dict.fromkeys(ref, 0)
    rng = np.random.default_rng(seed)
    arr = np.array([list(r) for r in rows])
    L = arr.shape[1]
    for _ in range(n_boot):
        cols = rng.integers(0, L, L)
        rep = ["".join(x) for x in arr[:, cols]]
        for s in splits(neighbour_joining(distance_matrix(rep, method), names)) & ref:
            counts[s] += 1
    allv = frozenset(tree.leaves())
    first = min(allv)
    for nd in tree.internal():
        s = frozenset(nd.leaves())
        key = s if first not in s else allv - s
        if key in counts:
            nd.support = 100.0 * counts[key] / max(n_boot, 1)
    return tree, {s: 100.0 * c / max(n_boot, 1) for s, c in counts.items()}


def layout(tree: Node) -> tuple[dict, list]:
    """Rectangular cladogram layout: {id(node): (x, y)} with x = distance from root, y = leaf order; plus the
    drawing segments [(x0, y0, x1, y1)]."""
    pos, segs = {}, []
    counter = [0]

    def rec(nd: Node, x: float) -> float:
        if not nd.children:
            y = float(counter[0])
            counter[0] += 1
        else:
            ys = [rec(c, x + c.length) for c in nd.children]
            y = float(np.mean([ys[0], ys[-1]]))
            segs.append((x, min(ys), x, max(ys)))
            for c, yc in zip(nd.children, ys):
                segs.append((x, yc, x + c.length, yc))
        pos[id(nd)] = (x, y)
        return y
    rec(tree, 0.0)
    return pos, segs
