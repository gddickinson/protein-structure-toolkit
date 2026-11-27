"""Family tools: progressive multiple alignment and per-column conservation."""
from __future__ import annotations

from functools import cache

import numpy as np

from .. import synth_seq
from ..core_msa import (column_score, consensus, js_conservation, progressive_msa, roc_auc, sequence_weights,
                        shannon_conservation, sp_score, onehot, column_freqs)
from ..core_tree import upgma
from ..draw import tree_image
from ..registry import Param, Tool, register
from ..results import Result
from ..seqdata import AA
from .common import records, series, unpack

MSA_HELP = ("Aligned FASTA (.fasta/.afa/.aln.fa): every row the same length, '-' or '.' for gaps. Produce one with "
            "the msa tool or Clustal Omega / MAFFT / MUSCLE.")
GROUPS = {**{a: (230, 140, 50) for a in "AVLIMFWC"}, **{a: (220, 70, 70) for a in "KRH"},
          **{a: (180, 90, 220) for a in "DE"}, **{a: (70, 200, 90) for a in "STNQ"}, "G": (240, 210, 60),
          "P": (240, 240, 120), **{a: (60, 190, 210) for a in "YH"}}


@cache
def demo_family():
    return synth_seq.family()


@cache
def big_family():
    """60 sequences (no indels) for conservation / variant demos."""
    rng = np.random.default_rng(11)
    tree = synth_seq.balanced_tree([f"seq{k:02d}" for k in range(60)], rng, 0.04, 0.2)
    cons = {k + 40: a for k, a in enumerate("TVGYGD")} | {12: "G", 13: "P", 77: "W", 90: "C"}
    return synth_seq.evolve(tree, 110, seed=11, conserved=cons)


def alignment_image(rows: list[str], cell_h: int = 8, cell_w: int = 3) -> np.ndarray:
    """Residues coloured by chemistry (hydrophobic orange, basic red, acidic purple, polar green, Gly yellow,
    aromatic Tyr/His cyan); gaps dark."""
    N, L = len(rows), len(rows[0]) if rows else 0
    cell_h = max(2, min(cell_h, 480 // max(N, 1)))
    cell_w = max(1, min(cell_w, 512 // max(L, 1)))
    img = np.zeros((N, L, 3), np.uint8) + np.array([16, 20, 36], np.uint8)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            if c in GROUPS:
                img[i, j] = GROUPS[c]
            elif c != "-":
                img[i, j] = (150, 150, 150)
    return np.repeat(np.repeat(img, cell_h, 0), cell_w, 1)


def _demo_msa():
    f = demo_family()
    return {"data": list(zip(f["names"], f["seqs"])), "truth": {"rows": f["true_rows"], "motif_cols": f["motif_cols"]}}


def _run_msa(data, gap_open, gap_extend, distance):
    recs, truth = unpack(data)
    recs = records(recs)
    if len(recs) < 2:
        raise ValueError("a multiple alignment needs at least two sequences")
    if len(recs) > 200:
        raise ValueError("this simple aligner is limited to 200 sequences; use MAFFT or Clustal Omega for more")
    names = [n for n, _ in recs]
    rows, D = progressive_msa([s for _, s in recs], gap_open, gap_extend, distance)
    res = Result(title=f"Progressive alignment of {len(rows)} sequences")
    res.metric("Columns", len(rows[0]), "", "Alignment length including gap columns.")
    res.metric("Gap fraction", float(np.mean([c == "-" for r in rows for c in r])), "", "Share of cells that are gaps.")
    if truth.get("rows"):
        res.metric("SP score", sp_score(rows, truth["rows"]), "", "Sum-of-pairs: fraction of truly homologous residue "
                   "pairs (from the simulation) placed in the same column (BAliBASE measure).")
        res.metric("Column score", column_score(rows, truth["rows"]), "", "Fraction of true columns reproduced "
                                                                          "exactly; "
                   "stricter than SP.")
    res.image("Alignment", alignment_image(rows), "Rows = sequences in input order, columns = alignment positions. "
              "Orange hydrophobic, red basic, purple acidic, green polar, yellow Gly, cyan Tyr/His; dark = gap.")
    tree, _ = upgma(D, names)
    res.image("Guide tree (UPGMA on pairwise distances)", tree_image(tree), "The order in which sequences and "
              "profiles were merged; not a phylogeny (use nj_tree).")
    width = 60
    blocks = []
    for k in range(0, len(rows[0]), width):
        cons_row = f"{'consensus':<12} {consensus(rows)[k:k + width]}"
        blocks += [f"{n[:12]:<12} {r[k:k + width]}" for n, r in zip(names, rows)] + [cons_row, ""]
    res.note("```\n" + "\n".join(blocks[:400]) + "\n```")
    res.note("**Reading it.** Check that known motifs line up in one column (here the TVGYGD filter). Gap placement "
             "in variable loops is the least reliable part of any alignment.")
    res.table("Aligned sequences (FASTA rows)", ["name", "aligned row"], [[n, r] for n, r in zip(names, rows)])
    return res


register(Tool(
    id="msa", title="Multiple sequence alignment (progressive)", area="Families & evolution", level="routine",
    summary="Align a protein family: pairwise distances, UPGMA guide tree, then profile-profile merges.",
    help="""**What it does.** Aligns many sequences at once so that homologous residues share a column, the
starting point for conservation, trees, coevolution and variant interpretation.

**When to use it.** You have a set of homologues (orthologues across species, or paralogues such as the three IP3
receptor or the two PIEZO genes) and want them column by column.

**How it works.** (1) All pairs are aligned (Needleman-Wunsch, BLOSUM62, affine gaps) and distance = 1 - identity
(k-mer distance for > 40 sequences, as in MUSCLE's first pass). (2) UPGMA builds a guide tree. (3) Following the
tree, sequences and then whole profiles are aligned: column-vs-column score = expected BLOSUM62 score
`sum_ab p_a q_b B(a,b)`, with the same affine-gap dynamic programming (Feng & Doolittle 1987; ClustalW).

**Pitfalls.** "Once a gap, always a gap": early merge errors are never revised (no iterative refinement or
consistency as in MAFFT, MUSCLE or T-Coffee). Use dedicated aligners for large or divergent families; this one is
transparent and fine for tens of sequences of moderate divergence.

**On the demo data.** 16 sequences simulated along a known 4-clade tree with substitutions and indels; the true
alignment is known, so the SP and column scores measure accuracy directly.""",
    input_kind="fasta", run=_run_msa, demo=_demo_msa,
    input_help="FASTA with 2-200 unaligned protein sequences (gaps are removed first).",
    params=[Param("gap_open", "Gap opening penalty", "float", 10.0, "Cost of opening a gap between profiles.", 1, 30,
                  0.5),
            Param("gap_extend", "Gap extension penalty", "float", 0.5, "Cost of each further gap position.", 0.0, 10,
                  0.1),
            Param("distance", "Guide-tree distance", "choice", "auto", "alignment = 1 - identity from pairwise "
                  "alignments (accurate, slower); kmer = shared 3-mers (fast); auto picks kmer above 40 sequences.",
                  choices=["auto", "alignment", "kmer"])],
    references=["Feng D.F., Doolittle R.F. (1987) Progressive sequence alignment as a prerequisite to correct "
                "phylogenetic trees. J Mol Evol 25:351-360.",
                "Thompson J.D., Higgins D.G., Gibson T.J. (1994) CLUSTAL W: improving the sensitivity of progressive "
                "multiple sequence alignment. Nucleic Acids Res 22:4673-4680.",
                "Thompson J.D., Plewniak F., Poch O. (1999) A comprehensive comparison of multiple sequence alignment "
                "programs. Nucleic Acids Res 27:2682-2690."],
    tags=["MSA", "Clustal", "profile", "guide tree", "homologues"]))


def _demo_cons():
    f = big_family()
    rates = f["rates"]
    return {"data": list(zip(f["names"], f["true_rows"])),
            "truth": {"invariant": sorted(f["conserved"]), "rates": rates}}


def _run_cons(data, method, window, reweight):
    recs, truth = unpack(data)
    recs = records(recs)
    rows = [r for _, r in recs]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("rows differ in length: conservation needs an alignment (use the msa tool first)")
    w = sequence_weights(onehot(rows).astype(int), 0.8) if reweight else None
    sc = js_conservation(rows, w, window, 0.5 if window else 0.0) if method == "jensen-shannon" else \
        shannon_conservation(rows, w)
    L = len(rows[0])
    res = Result(title=f"Conservation ({method})")
    res.metric("Columns", L, "", "Alignment length.")
    res.metric("Sequences", len(rows), "", "Rows in the alignment.")
    if w is not None:
        res.metric("Effective sequences", float(w.sum()), "", "Sum of redundancy weights (1 / number of rows >= 80 % "
                   "identical): how much independent information the family holds.")
    if truth.get("invariant"):
        lab = np.zeros(L, bool)
        lab[truth["invariant"]] = True
        res.metric("AUC invariant sites", roc_auc(sc, lab), "", "Probability that a truly invariant (planted) column "
                   "scores higher than a variable one.")
        from scipy.stats import spearmanr
        rho = spearmanr(sc, -np.asarray(truth["rates"])).statistic
        res.metric("Spearman vs true rate", rho, "", "Rank correlation between conservation and the negative "
                   "simulated substitution rate of each column (higher = better).")
    x = np.arange(1, L + 1)
    ser = [series(x, sc, f"{method} score", "bar")]
    if truth.get("invariant"):
        ser.append(series(np.array(truth["invariant"]) + 1, sc[truth["invariant"]], "planted invariant", "scatter",
                          "var(--accent2)"))
    res.plot("Conservation per column", ser, "alignment column", "score",
             caption="Higher = more conserved. Gappy columns are down-weighted by their residue fraction.")
    f = column_freqs(onehot(rows), w)[:, :20]
    res.image("Residue frequencies (20 amino acids x columns)", f.T, "Rows A R N D C Q E G H I L K M F P S T W Y V "
              "(top to bottom); bright = frequent. Invariant columns show one bright cell.", cmap="viridis", vmin=0,
              vmax=1)
    top = np.argsort(-sc)[:20]
    cons = consensus(rows)
    res.table("Most conserved columns", ["column", "score", "consensus", "top residue", "frequency"],
              [[int(j + 1), round(float(sc[j]), 3), cons[j], AA[int(f[j].argmax())], round(float(f[j].max()), 2)]
               for j in top])
    res.note("**Reading it.** Invariant columns usually mark function (catalytic, binding, selectivity-filter or "
             "gating residues) or structure (Gly in tight turns, Pro, Cys in disulfides). Mutations there are the "
             "prime suspects for disease variants.")
    return res


register(Tool(
    id="conservation", title="Conservation per column", area="Families & evolution", level="routine",
    summary="Score every alignment column by Jensen-Shannon divergence or Shannon entropy; find invariant sites.",
    help="""**What it does.** Scores how conserved each column of a multiple alignment is and lists the most
conserved positions with their consensus residue.

**When to use it.** Locating functionally important residues (pore, gate, ligand-binding sites), choosing
residues for mutagenesis, mapping conservation onto a structure, and as input for variant-effect scoring.

**How it works.** Shannon: `1 - H / log2(20)` with `H = -sum p_a log2 p_a`. Jensen-Shannon (Capra & Singh 2007):
divergence of the column distribution p from the background q (BLOSUM62 frequencies)
`JS = 1/2 KL(p || m) + 1/2 KL(q || m)`, `m = (p + q)/2`, which rewards columns rich in rare residues (Trp, Cys).
Both are multiplied by the column's non-gap fraction; JS is optionally smoothed with neighbouring columns
(window, lambda = 0.5). Optional sequence weighting down-weights near-duplicate sequences (80 % identity).

**Pitfalls.** Too few or too similar sequences make everything look conserved: check the effective number of
sequences. Misaligned regions lower scores. Conservation shows constraint, not which function it serves.

**On the demo data.** 60 sequences evolved along a known tree with per-column rates (gamma distributed) and ten
invariant columns (a TVGYGD filter, Gly, Pro, Trp, Cys); scores are compared with the true rates.""",
    input_kind="msa", run=_run_cons, demo=_demo_cons, input_help=MSA_HELP,
    params=[Param("method", "Score", "choice", "jensen-shannon", "jensen-shannon = divergence from background "
                  "(Capra & Singh 2007, usually better at finding functional sites); shannon = 1 - normalised entropy.",
                  choices=["jensen-shannon", "shannon"]),
            Param("window", "Smoothing half-window", "int", 0, "For Jensen-Shannon: mix each column with the mean of "
                  "this many neighbours on each side (0 = off; 3 is the published default).", 0, 7, 1, unit="cols"),
            Param("reweight", "Sequence weighting", "bool", True, "Down-weight near-identical sequences (80 % "
                  "identity clusters) so over-sampled subfamilies do not dominate.")],
    references=["Capra J.A., Singh M. (2007) Predicting functionally important residues from sequence conservation. "
                "Bioinformatics 23:1875-1882.",
                "Valdar W.S.J. (2002) Scoring residue conservation. Proteins 48:227-241."],
    tags=["entropy", "Jensen-Shannon", "invariant", "functional sites", "consensus"]))
