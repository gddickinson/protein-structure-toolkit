"""Family tools (2): neighbour-joining tree with bootstrap, percent-identity matrix and clustering."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from ..core_msa import identity_matrix
from ..core_tree import bootstrap, distance_matrix, newick, robinson_foulds
from ..draw import tree_image
from ..registry import Param, Tool, register
from ..results import Result
from .common import records, unpack
from .family import MSA_HELP, demo_family


def _demo_tree():
    f = demo_family()
    return {"data": list(zip(f["names"], f["true_rows"])), "truth": {"tree": f["tree"], "clade": f["clade"]}}


def _monophyletic(tree, members: set) -> bool:
    allv = set(tree.leaves())
    for nd in [tree] + tree.internal():
        s = set(nd.leaves())
        if s == members or allv - s == members:
            return True
    return False


def _run_tree(data, distance, n_boot, seed):
    recs, truth = unpack(data)
    recs = records(recs)
    if len(recs) < 4:
        raise ValueError("a tree needs at least 4 sequences")
    names = [n for n, _ in recs]
    if len(set(names)) != len(names):
        raise ValueError("sequence names must be unique")
    rows = [r for _, r in recs]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("rows differ in length: build an alignment first (msa tool)")
    tree, support = bootstrap(rows, names, n_boot, distance, seed)
    res = Result(title=f"Neighbour-joining tree ({distance} distances, {n_boot} bootstraps)")
    res.metric("Sequences", len(names), "", "Leaves of the tree.")
    vals = list(support.values())
    if n_boot:
        res.metric("Mean bootstrap", float(np.mean(vals)) if vals else None, "%", "Average % of resampled alignments "
                   "that reproduce each internal branch. >= 70 % is commonly taken as well supported.")
    if truth.get("tree"):
        rf, mx = robinson_foulds(tree, truth["tree"])
        res.metric("Robinson-Foulds distance", rf, f"of {mx}", "Number of branches (splits) present in only one of the "
                   "estimated and the true (simulated) tree; 0 = identical unrooted topology.")
        clades = {}
        for n, c in truth["clade"].items():
            clades.setdefault(c, set()).add(n)
        ok = sum(_monophyletic(tree, m) for m in clades.values())
        res.metric("True clades recovered", f"{ok}/{len(clades)}", "", "Simulated clades that form one group.")
    res.image("Tree (bootstrap % at nodes)", tree_image(tree, clade_of=truth.get("clade")),
              "Branch lengths in substitutions per site; numbers = bootstrap support. Rooted at the last join "
              "(NJ trees are unrooted: root with an outgroup for direction of evolution).")
    D = distance_matrix(rows, distance)
    res.image("Distance matrix", D, "Pairwise evolutionary distances (input order); dark = similar.", cmap="magma")
    res.note("**Newick** (paste into iTOL, FigTree or Dendroscope):\n\n```\n" + newick(tree) + "\n```")
    res.table("Branch support", ["clade (smaller side)", "bootstrap %"],
              sorted([[" ".join(sorted(s)), round(v, 1)] for s, v in support.items()], key=lambda r: -r[1]))
    return res


register(Tool(
    id="nj_tree", title="Neighbour-joining tree with bootstrap", area="Families & evolution", level="routine",
    summary="Distance tree from an alignment (Kimura protein distance, NJ) with column-bootstrap support.",
    help="""**What it does.** Builds a phylogenetic tree from a multiple alignment and tells you how strongly the
data support each branch.

**When to use it.** Sorting a gene family into subfamilies (e.g. IP3R1/2/3 orthologues across vertebrates), checking
whether a sequence groups with the expected orthologues, picking representative sequences.

**How it works.** Distances: p = fraction of differing sites (gap columns skipped per pair), corrected for multiple
hits with Kimura's protein formula `d = -ln(1 - p - 0.2 p^2)`. Neighbour joining (Saitou & Nei 1987) repeatedly
joins the pair minimising `Q(i,j) = (n - 2) d(i,j) - sum_k d(i,k) - sum_k d(j,k)`. Bootstrap (Felsenstein 1985):
alignment columns are resampled with replacement, the tree rebuilt, and each branch scored by how often it recurs.

**Pitfalls.** NJ is fast and consistent but less accurate than maximum likelihood (IQ-TREE, RAxML) for divergent
data; long-branch attraction can mislead it. Bootstrap measures sampling stability, not truth. The tree is
unrooted; the drawing is rooted arbitrarily.

**On the demo data.** The 16-sequence family simulated on a known 4-clade tree (true alignment as input), so the
Robinson-Foulds distance and clade recovery are measured against the real history.""",
    input_kind="msa", run=_run_tree, demo=_demo_tree, input_help=MSA_HELP + " Names must be unique.",
    params=[Param("distance", "Distance", "choice", "kimura", "kimura = p-distance corrected for multiple "
                  "substitutions (Kimura 1983); p = raw fraction of differences (underestimates long distances).",
                  choices=["kimura", "p"]),
            Param("n_boot", "Bootstrap replicates", "int", 100, "How many column-resampled trees to build (0 = none). "
                  "100 is enough for a first look; 1000 for publication.", 0, 1000, 10),
            Param("seed", "Random seed", "int", 0, "Seed for resampling, so the support values are reproducible.",
                  0, 10_000, 1)],
    references=["Saitou N., Nei M. (1987) The neighbor-joining method: a new method for reconstructing phylogenetic "
                "trees. Mol Biol Evol 4:406-425.",
                "Felsenstein J. (1985) Confidence limits on phylogenies: an approach using the bootstrap. Evolution "
                "39:783-791.",
                "Kimura M. (1983) The Neutral Theory of Molecular Evolution. Cambridge University Press.",
                "Robinson D.F., Foulds L.R. (1981) Comparison of phylogenetic trees. Math Biosci 53:131-147."],
    tags=["phylogeny", "neighbour joining", "bootstrap", "Newick", "orthologues"]))


def _demo_ident():
    f = demo_family()
    return {"data": list(zip(f["names"], f["true_rows"])), "truth": {"clade": f["clade"]}}


def _run_ident(data, threshold, n_clusters):
    recs, truth = unpack(data)
    recs = records(recs)
    if len(recs) < 2:
        raise ValueError("need at least two aligned sequences")
    names = [n for n, _ in recs]
    rows = [r for _, r in recs]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("rows differ in length: build an alignment first (msa tool)")
    pid = identity_matrix(rows)
    D = squareform(np.clip(100 - pid, 0, None), checks=False)
    Z = linkage(D, "average")
    lab = fcluster(Z, n_clusters, "maxclust") if n_clusters > 0 else fcluster(Z, 100 - threshold, "distance")
    order = leaves_list(Z)
    res = Result(title="Percent identity matrix and clusters")
    res.metric("Clusters", int(lab.max()), "", f"Groups from average-linkage clustering cut at "
               f"{'the requested number' if n_clusters else f'{threshold:g} % identity'}.")
    off = pid[~np.eye(len(pid), dtype=bool)]
    res.metric("Mean pairwise identity", float(off.mean()), "%", "Average over all pairs (aligned positions only).")
    res.metric("Min / max identity", f"{off.min():.0f} / {off.max():.0f}", "%", "Most and least similar pairs.")
    if truth.get("clade"):
        true = [truth["clade"][n] for n in names]
        res.metric("Adjusted Rand index", adjusted_rand_score(true, lab), "", "Agreement between clusters and the "
                   "simulated clades (1 = identical partition, 0 = chance).")
    res.image("Identity matrix (clustered order)", pid[np.ix_(order, order)],
              "Rows/columns reordered by the clustering; bright = identical. Blocks on the diagonal = subfamilies.",
              cmap="viridis", vmin=max(0, float(off.min()) - 5), vmax=100)
    res.table("Identity matrix (%)", ["sequence"] + [names[i] for i in order],
              [[names[i]] + [round(float(pid[i, j]), 1) for j in order] for i in order])
    res.table("Clusters", ["sequence", "cluster"], [[names[i], int(lab[i])] for i in order])
    res.note("**Reading it.** Typical thresholds: > 90 % near-identical (redundant for coevolution), 40-90 % "
             "orthologues / close paralogues, < 25 % remote homologues where alignment quality drops.")
    return res


register(Tool(
    id="identity_matrix", title="Percent-identity matrix and clustering", area="Families & evolution",
    level="routine",
    summary="All-against-all identity from an alignment, clustered into subfamilies (average linkage).",
    help="""**What it does.** Computes the percent identity of every pair of aligned sequences, orders them by
average-linkage clustering, and cuts the dendrogram into subfamilies.

**When to use it.** Getting an overview of a family, removing redundancy before conservation or coevolution,
choosing templates for homology modelling (highest identity), reporting how similar paralogues are.

**How it works.** Identity = identical residues / columns where both sequences have a residue. Distance = 100 -
identity; scipy average linkage (UPGMA); clusters by a distance cut (100 - threshold) or a fixed number.

**Pitfalls.** Identity over aligned columns ignores how much of each sequence aligns (a short fragment can be 100 %
identical). Clustering is not a phylogeny; use nj_tree for evolutionary relationships.

**On the demo data.** The simulated 16-sequence, 4-clade family; the Adjusted Rand index compares the clusters with
the true clades.""",
    input_kind="msa", run=_run_ident, demo=_demo_ident, input_help=MSA_HELP,
    params=[Param("threshold", "Cluster identity cut", "float", 70.0, "Sequences more identical than this (on average "
                  "linkage) fall in the same cluster.", 10, 99, 1, unit="%"),
            Param("n_clusters", "Number of clusters", "int", 0, "Force this many clusters instead (0 = use the "
                                                                "identity "
                  "cut).", 0, 50, 1)],
    references=["Sokal R.R., Michener C.D. (1958) A statistical method for evaluating systematic relationships. Univ "
                "Kansas Sci Bull 38:1409-1438.",
                "Hubert L., Arabie P. (1985) Comparing partitions. J Classif 2:193-218."],
    tags=["identity", "similarity", "clustering", "redundancy", "subfamilies"]))
