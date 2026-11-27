"""Sequence tools (2): pairwise alignment, PROSITE motif search, low complexity and disorder."""
from __future__ import annotations

import numpy as np

from .. import core_seq as cs
from .. import synth_seq
from ..core_align import align_pair, aligned_pairs
from ..registry import Param, Tool, register
from ..results import Result
from ..seqdata import AA, BLOSUM62, blosum_lookup, encode
from .common import band, records, segments_table, series, unpack
from .sequence import FASTA_HELP


def _demo_align():
    f = synth_seq.family()
    i, j = f["names"].index("A1"), f["names"].index("C2")
    ra, rb = f["true_rows"][i], f["true_rows"][j]
    keep = [k for k in range(len(ra)) if ra[k] != "-" or rb[k] != "-"]
    ra, rb = "".join(ra[k] for k in keep), "".join(rb[k] for k in keep)
    return {"data": [("A1", f["seqs"][i]), ("C2", f["seqs"][j])], "truth": {"rows": (ra, rb)}}


def _alignment_text(a: str, b: str, width: int = 60) -> str:
    mid = "".join("|" if x == y and x != "-" else ":" if x in AA and y in AA and BLOSUM62[AA.index(x), AA.index(y)] > 0
                  else " " for x, y in zip(a, b))
    out = []
    for k in range(0, len(a), width):
        out += [a[k:k + width], mid[k:k + width], b[k:k + width], ""]
    return "\n".join(out)


def _run_align(data, mode, gap_open, gap_extend):
    recs, truth = unpack(data)
    recs = records(recs)
    if len(recs) < 2:
        raise ValueError("pairwise alignment needs two sequences in the FASTA file")
    (na, a), (nb, b) = recs[0], recs[1]
    a, b = cs.clean(a), cs.clean(b)
    al = align_pair(a, b, gap_open, gap_extend, local=(mode == "local"))
    st = al.stats()
    res = Result(title=f"{mode.title()} alignment: {na} vs {nb}")
    res.metric("Score", al.score, "", "Sum of BLOSUM62 scores minus gap penalties for the best alignment.")
    res.metric("Identity", 100 * st["identity"], "%", "Identical pairs / aligned (non-gap) columns.")
    res.metric("Similarity", 100 * st["similarity"], "%", "Pairs with a positive BLOSUM62 score / aligned columns.")
    res.metric("Gaps", st["gaps"], "cols", "Alignment columns with a gap in either sequence.")
    if truth.get("rows"):
        tp = aligned_pairs(*truth["rows"])
        got = aligned_pairs(al.a, al.b, al.start_a, al.start_b)
        res.metric("Accuracy vs true alignment", len(tp & got) / max(len(tp), 1), "", "Fraction of residue pairs of "
                                                                                      "the "
                   "true (simulated) alignment that this alignment reproduces.")
    S = blosum_lookup(encode(a), encode(b))
    path = [(i, j) for i, j in aligned_pairs(al.a, al.b, al.start_a, al.start_b)]
    res.image("Score matrix and alignment path", S, f"BLOSUM62 score of every residue pair ({na} rows, {nb} "
              "columns); circles = the aligned pairs. A diagonal stripe of high scores is homology.", cmap="magma",
              overlay=[{"x": [j for _, j in path], "y": [i for i, _ in path], "color": "#3dff8f", "r": 0.6}])
    res.note("```\n" + _alignment_text(al.a, al.b) + "\n```\n`|` identical, `:` similar (BLOSUM62 > 0).")
    res.note("**Reading it.** Above ~30 % identity over 100+ residues two proteins are very likely homologous; 20-30 % "
             "is the 'twilight zone' where alignment errors grow; below that, use profile methods.")
    return res


register(Tool(
    id="pairwise_align", title="Pairwise alignment (Needleman-Wunsch / Smith-Waterman)", area="Sequence",
    level="routine",
    summary="Global or local alignment of two proteins with BLOSUM62 and affine gaps; identity and similarity.",
    help="""**What it does.** Finds the highest-scoring alignment of two protein sequences, either end to end
(global, Needleman-Wunsch) or the best matching region only (local, Smith-Waterman), and reports identity,
similarity and the alignment itself.

**When to use it.** Comparing a protein with a homologue or paralogue (e.g. two IP3 receptor isoforms), mapping a
mutation between species, checking a construct against its reference.

**How it works.** Dynamic programming with three states (match, gap in A, gap in B; Gotoh 1982): a gap of length k
costs `open + (k - 1) * extend`. Substitutions score with BLOSUM62 (Henikoff & Henikoff 1992). Each row of the DP
matrix is computed with numpy (running maximum for the gap state), then the path is traced back.

**Pitfalls.** Global alignment of a short domain against a long protein forces long end gaps: use local mode.
Identity depends on the denominator (here: aligned columns). Penalties 10/0.5 match EMBOSS needle; BLAST uses 11/1.

**On the demo data.** Two members of a simulated family from different clades (A1 and C2) whose true alignment is
known from the simulation (indels tracked), so the accuracy metric checks the aligner directly.""",
    input_kind="fasta", run=_run_align, demo=_demo_align,
    input_help=FASTA_HELP + " The first two sequences are aligned.",
    params=[Param("mode", "Mode", "choice", "global", "global = whole sequences end to end (Needleman-Wunsch); local "
                  "= best matching region only (Smith-Waterman).", choices=["global", "local"]),
            Param("gap_open", "Gap opening penalty", "float", 10.0, "Cost of starting a gap (first gap position).",
                  0.5, 30, 0.5),
            Param("gap_extend", "Gap extension penalty", "float", 0.5, "Cost of each further gap position (must not "
                  "exceed the opening penalty).", 0.0, 10, 0.1)],
    references=["Needleman S.B., Wunsch C.D. (1970) A general method applicable to the search for similarities in the "
                "amino acid sequence of two proteins. J Mol Biol 48:443-453.",
                "Smith T.F., Waterman M.S. (1981) Identification of common molecular subsequences. J Mol Biol "
                "147:195-197.",
                "Gotoh O. (1982) An improved algorithm for matching biological sequences. J Mol Biol 162:705-708.",
                "Henikoff S., Henikoff J.G. (1992) Amino acid substitution matrices from protein blocks. PNAS "
                "89:10915-10919."],
    tags=["alignment", "BLOSUM62", "identity", "homology", "needle", "water"]))


def _demo_motif():
    seq, truth = synth_seq.membrane_protein()
    return {"data": [("synthetic 6-TM channel", seq)], "truth": truth}


def _run_motif(data, pattern, library):
    recs, truth = unpack(data)
    recs = records(recs)
    pats = {}
    if pattern.strip():
        pats["custom: " + pattern.strip()] = pattern.strip()
    if library or not pats:
        pats.update(cs.PROSITE_LIBRARY)
    hits, summary = [], []
    for nm, s in recs:
        s = cs.clean(s)
        for label, p in pats.items():
            found = cs.find_motifs(s, p)
            hits += [[nm, label, a + 1, b, m] for a, b, m in found]
            if nm == recs[0][0]:
                expected = round(cs.expected_random_hits(p, len(s)), 2)
                summary.append([label, p, cs.prosite_to_regex(p), len(found), expected])
    res = Result(title="Motif search")
    res.metric("Hits", len(hits), "", "All (overlapping) matches of all patterns in all sequences.")
    if truth.get("motifs"):
        planted = truth["motifs"]
        ok = sum(any(h[1] == name and h[2] - 1 == a for h in hits) for name, a, _ in planted)
        res.metric("Planted motifs found", f"{ok}/{len(planted)}", "", "Planted motif instances matched at the right "
                   "position.")
    res.table("Patterns: observed vs expected by chance", ["pattern", "PROSITE", "regex", "hits (first seq)",
                                                            "expected in random seq"], summary,
              caption="Expected = (L - span + 1) x product of per-position probabilities with average composition.")
    res.table("Matches", ["sequence", "pattern", "start", "end", "match"], hits)
    first = cs.clean(recs[0][1])
    labs = list(pats)
    ser = [series([h[2] for h in hits if h[1] == lab and h[0] == recs[0][0]],
                  [k + 1] * sum(1 for h in hits if h[1] == lab and h[0] == recs[0][0]), lab[:38], "scatter")
           for k, lab in enumerate(labs)]
    res.plot("Where the matches are (first sequence)", [s for s in ser if s["x"]] or [series([1], [0], "", "scatter")],
             f"residue (1-{len(first)})", "pattern #", caption="Pattern numbers follow the table order.")
    res.note("**Reading it.** Short, permissive patterns (PKC, CK2 sites) match by chance many times in any protein: "
             "compare observed with expected before believing a hit. Long, specific signatures (Walker A, EF-hand, "
             "the K+ channel filter) are informative.")
    return res


register(Tool(
    id="motif_search", title="Motif / pattern search (PROSITE syntax)", area="Sequence", level="routine",
    summary="Find PROSITE-style patterns (glycosylation, P-loop, EF-hand, K+ filter...) and compare with chance.",
    help="""**What it does.** Searches the sequences for short sequence patterns written in PROSITE syntax (or a
built-in library: N-glycosylation, PKC and CK2 phosphorylation sites, the Walker A P-loop, the EF-hand Ca2+-binding
loop and the K+ channel selectivity filter), and tells you how many matches a random sequence would give.

**When to use it.** Annotating a new sequence: possible glycosylation of an extracellular loop, nucleotide-binding
or Ca2+-binding motifs, the signature of a channel family.

**How it works.** PROSITE syntax becomes a regular expression: `x` any residue, `[ST]` one of, `{P}` anything but,
`x(2,4)` repeats, `-` separates positions, `<`/`>` anchor to the ends. Matches are searched with a look-ahead so
overlapping hits are all reported. Expected chance hits = (L - span + 1) x product of per-position probabilities
under average amino-acid composition.

**Pitfalls.** A pattern match is a hypothesis, not a function: N-x-S/T is only glycosylated in the lumen /
extracellular side, kinase sites need context and accessibility. The built-in EF-hand and K+-filter patterns are
simplified versions written for this toolkit, not the official PROSITE entries.

**On the demo data.** The synthetic channel has a planted N-glycosylation site, a TVGYGD filter, a Walker A and an
EF-hand loop; random background residues create extra chance matches of the short patterns.""",
    input_kind="fasta", run=_run_motif, demo=_demo_motif, input_help=FASTA_HELP + " All sequences are searched.",
    params=[Param("pattern", "Custom pattern", "str", "", "A PROSITE pattern, e.g. N-{P}-[ST]-{P} or C-x(2,4)-C-x(3)-"
                  "[LIVMFYWC]. Leave empty to use only the built-in library.", ),
            Param("library", "Also search the library", "bool", True, "Search the built-in motif library as well as "
                  "the custom pattern.")],
    references=["Sigrist C.J.A. et al. (2013) New and continuing developments at PROSITE. Nucleic Acids Res "
                "41:D344-D347.",
                "Heginbotham L., Lu Z., Abramson T., MacKinnon R. (1994) Mutations in the K+ channel signature "
                "sequence. Biophys J 66:1061-1067."],
    tags=["PROSITE", "regex", "motif", "glycosylation", "phosphorylation", "EF-hand", "P-loop"]))


def _demo_lc():
    seq, truth = synth_seq.membrane_protein()
    return {"data": [("synthetic 6-TM channel", seq)], "truth": truth}


def _run_lc(data, window, trigger, extend, disorder_window):
    recs, truth = unpack(data)
    name, seq = records(recs)[0]
    seq = cs.clean(seq)
    lc, H = cs.low_complexity(seq, window, trigger, extend)
    hh, rr, dis = cs.charge_hydropathy(seq, disorder_window)
    dis_segs = cs.segments(dis > 0, 10)
    n = len(seq)
    res = Result(title=f"Low complexity and disorder: {name}")
    res.metric("Low-complexity residues", sum(e - s for s, e in lc), "res", "Residues in SEG-like masked segments.")
    res.metric("Predicted disordered", sum(e - s for s, e in dis_segs), "res", "Residues in >= 10-residue runs above "
               "the Uversky charge-hydropathy boundary.")
    for key, segs, label in (("low_complexity", lc, "Low-complexity F1"), ("disordered", dis_segs, "Disorder F1")):
        if truth.get(key):
            f1 = cs.residue_f1(cs.mask_from_segments(n, segs), cs.mask_from_segments(n, truth[key]))
            res.metric(label, f1, "", "Per-residue agreement with the planted segments (1 = exact).")
    x = np.arange(1, n + 1)
    ser = [series(x, H, f"entropy (bits, window {window})"),
           series([1, n], [trigger, trigger], "trigger", color="var(--warn)", dash=True),
           band(lc, n, -0.5, "low complexity", "var(--accent3)")]
    if truth.get("low_complexity"):
        ser.append(band(truth["low_complexity"], n, -1.0, "planted LC", "var(--accent2)"))
    res.plot("Local sequence entropy (SEG-like)", ser, "residue", "bits")
    ser2 = [series(x, dis, "boundary - <H>  (> 0 = disordered)"), series([1, n], [0, 0], "", color="var(--mute)"),
            band(dis_segs, n, -0.3, "predicted disordered", "var(--accent3)")]
    if truth.get("disordered"):
        ser2.append(band(truth["disordered"], n, -0.45, "planted disordered", "var(--accent2)"))
    res.plot("Charge-hydropathy disorder score", ser2, "residue", "score")
    res.table("Segments", ["kind", "start", "end", "length", "sequence"],
              segments_table(lc, seq, "low complexity") + segments_table(dis_segs, seq, "disordered"))
    res.note("**Reading it.** Low-complexity stretches (poly-Q, Ser/Gly linkers) inflate alignment and BLAST scores: "
             "mask them first. Charged, hydrophobic-poor regions are often intrinsically disordered: expect low "
             "pLDDT in AlphaFold models and no density in crystal structures.")
    return res


register(Tool(
    id="low_complexity", title="Low complexity and disorder", area="Sequence", level="routine",
    summary="SEG-like entropy masking of low-complexity stretches and a charge-hydropathy disorder estimate.",
    help="""**What it does.** Flags compositionally biased (low-complexity) stretches with a SEG-like entropy scan,
and likely intrinsically disordered regions with the Uversky charge-hydropathy rule.

**When to use it.** Before alignment or database searches (mask poly-Q and linkers), when designing constructs
(trim disordered termini for crystallography), and when interpreting low-confidence regions of predicted models.

**How it works.** Complexity = Shannon entropy `H = -sum p_a log2 p_a` of the residues in a window (SEG uses 12);
segments seed where H <= trigger and extend while H <= extend (Wootton & Federhen 1993). Disorder: with the mean
scaled Kyte-Doolittle hydropathy <H> (0-1) and the absolute mean net charge <R> of a window, a residue is in a
disordered region when `<H> < (<R> + 1.151) / 2.785` (Uversky et al. 2000).

**Pitfalls.** The entropy here is the simple Shannon form, not SEG's full probability-based K1/K2 statistics.
Charge-hydropathy only detects disorder caused by composition; it misses disordered regions with ordinary
composition and can flag highly charged helices. Dedicated predictors (IUPred, metapredict) are more accurate.

**On the demo data.** A poly-Q stretch (low complexity) and two charged, Pro/Ser-rich termini (disordered) are
planted in the synthetic channel sequence.""",
    input_kind="fasta", run=_run_lc, demo=_demo_lc, input_help=FASTA_HELP + " The first sequence is analysed.",
    params=[Param("window", "Entropy window", "int", 12, "Residues per entropy window (SEG default 12).", 6, 40, 1,
                  unit="res"),
            Param("trigger", "Trigger entropy", "float", 2.2, "Seeds a low-complexity segment where the window "
                  "entropy is at or below this (bits; max for 12 residues is log2(12) = 3.58).", 0.5, 3.5, 0.1),
            Param("extend", "Extension entropy", "float", 2.5, "Segments grow while the entropy stays at or below "
                  "this; must be >= the trigger.", 0.5, 3.6, 0.1),
            Param("disorder_window", "Disorder window", "int", 21, "Residues averaged for the charge-hydropathy "
                  "disorder score.", 7, 51, 2, unit="res")],
    references=["Wootton J.C., Federhen S. (1993) Statistics of local complexity in amino acid sequences and sequence "
                "databases. Comput Chem 17:149-163.",
                "Uversky V.N., Gillespie J.R., Fink A.L. (2000) Why are 'natively unfolded' proteins unstructured "
                "under physiologic conditions? Proteins 41:415-427."],
    tags=["SEG", "entropy", "IDR", "intrinsically disordered", "masking", "poly-Q"]))

