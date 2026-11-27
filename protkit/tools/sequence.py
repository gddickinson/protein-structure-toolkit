"""Sequence tools: properties, hydropathy / TM helices, pairwise alignment, motif search, low complexity & disorder."""
from __future__ import annotations

import numpy as np

from .. import core_seq as cs
from .. import synth_seq
from ..registry import Param, Tool, register
from ..results import Result
from ..seqdata import AA, BACKGROUND
from .common import band, records, segments_table, series, unpack

FASTA_HELP = "FASTA text (.fasta/.fa/.txt): '>name' lines followed by the sequence; one bare sequence also works."
CONTROLS = [("control: glycine", "G", 75.07), ("control: Gly-Gly", "GG", 132.12), ("control: tryptophan", "W", 204.23)]


def _demo_props():
    seq, truth = synth_seq.membrane_protein()
    recs = [("synthetic 6-TM channel", seq)] + [(n, s) for n, s, _ in CONTROLS]
    return {"data": recs, "truth": {"mw": {n: m for n, _, m in CONTROLS}}}


def _run_props(data, pka_set, ph):
    recs, truth = unpack(data)
    recs = records(recs)
    rows = []
    for name, s in recs:
        s = cs.clean(s)
        e_red, e_ox = cs.extinction_coefficient(s)
        mw = cs.molecular_weight(s)
        rows.append([name, len(s), round(mw, 2), round(cs.isoelectric_point(s, pka_set), 2),
                     round(cs.net_charge(s, ph, pka_set), 2), e_red, e_ox, round(e_ox / mw, 3) if mw else None,
                     round(cs.gravy(s), 3)])
    name, s = recs[0][0], cs.clean(recs[0][1])
    r0 = rows[0]
    res = Result(title=f"Properties: {name}")
    res.metric("Length", r0[1], "aa", "Number of residues (letters other than A-Z removed).")
    res.metric("Molecular weight", r0[2] / 1000, "kDa", "Average mass: sum of residue masses + one water (ExPASy "
                                                        "table).")
    res.metric("pI", r0[3], "", f"pH where the net charge is zero ({pka_set} pKa set). Sets do differ by up to ~0.5.")
    res.metric(f"Net charge at pH {ph:g}", r0[4], "e", "Henderson-Hasselbalch sum over termini and ionisable side "
                                                       "chains.")
    res.metric("Extinction 280 nm", r0[6], "M-1 cm-1", "Pace et al. 1995: 5500 per Trp, 1490 per Tyr, 125 per cystine "
               "(value shown assumes all Cys paired).")
    res.metric("GRAVY", r0[8], "", "Mean Kyte-Doolittle hydropathy; > 0 suggests a hydrophobic (often membrane) "
                                   "protein.")
    if truth.get("mw"):
        err = [abs(r[2] - truth["mw"][r[0]]) for r in rows if r[0] in truth["mw"]]
        res.metric("Control mass error (max)", max(err), "Da", "Largest |computed - textbook| average mass over the "
                   "control peptides in the demo (Gly 75.07, Gly-Gly 132.12, Trp 204.23 Da).")
    res.table("Per sequence", ["name", "length", "MW (Da)", "pI", f"charge pH {ph:g}", "eps280 reduced",
                               "eps280 cystines", "Abs 0.1% (1 g/L)", "GRAVY"], rows)
    comp = cs.composition(s)
    n = max(len(s), 1)
    res.plot("Amino-acid composition", [
        series(range(20), [100 * comp[a] / n for a in AA], "this sequence (%)", "bar"),
        series(range(20), 100 * BACKGROUND, "typical protein (%)", "bar")],
        "residue (A R N D C Q E G H I L K M F P S T W Y V)", "%",
        caption="x positions follow A R N D C Q E G H I L K M F P S T W Y V. Compare with typical proteins.")
    phs = np.linspace(0, 14, 57)
    res.plot("Titration curve", [series(phs, [cs.net_charge(s, p, pka_set) for p in phs], "net charge"),
                                 series([r0[3], r0[3]], [-5, 5], "pI", color="var(--accent2)", dash=True)],
             "pH", "net charge (e)", caption="Net charge vs pH; it crosses zero at the pI.")
    res.note(f"**Reading it.** At pH {ph:g} the protein carries {r0[4]:+.1f} charges. Use the extinction "
             "coefficient (and Abs 0.1%) to turn A280 into concentration: c [M] = A280 / (eps x path length).")
    return res


register(Tool(
    id="seq_props", title="Sequence properties (MW, pI, extinction)", area="Sequence", level="routine",
    summary="Molecular weight, isoelectric point, net charge, extinction coefficient, GRAVY and composition.",
    help="""**What it does.** Computes the basic physico-chemical numbers every protein lab needs: average molecular
weight, isoelectric point (pI), net charge at a chosen pH, molar extinction coefficient at 280 nm, the grand average
of hydropathy (GRAVY) and the amino-acid composition, for every sequence in the file.

**When to use it.** Planning expression and purification (SDS-PAGE size, ion-exchange resin choice from the pI,
buffer pH), and converting A280 readings to concentration.

**How it works.** MW = sum of average residue masses + 18.015 Da (one water). Net charge
`q(pH) = sum n_i / (1 + 10^(pH - pKa_i))` for N-terminus, Lys, Arg, His minus `sum n_j / (1 + 10^(pKa_j - pH))` for
C-terminus, Asp, Glu, Cys, Tyr; the pI is found by bisection where q = 0. Extinction (Pace et al. 1995):
`eps = 5500 n_W + 1490 n_Y + 125 n_cystine`.

**Pitfalls.** pI depends on the pKa set (EMBOSS vs Lehninger differ by up to ~0.5 pH units) and ignores folding,
modifications and buried groups. A protein without Trp/Tyr has eps280 = 0: measure at 205/214 nm instead.
Masses are for the unmodified chain (no signal peptide removal, glycosylation or disulfide H loss).

**On the demo data.** A synthetic six-TM channel-like protein plus three control peptides with textbook masses;
the control mass error shows the mass table is right.""",
    input_kind="fasta", run=_run_props, demo=_demo_props, input_help=FASTA_HELP,
    params=[Param("pka_set", "pKa set", "choice", "EMBOSS", "Which table of side-chain pKa values to use for pI and "
                  "charge. EMBOSS matches the EMBOSS iep program; Lehninger is the biochemistry-textbook set.",
                  choices=["EMBOSS", "Lehninger"]),
            Param("ph", "pH for net charge", "float", 7.4, "pH at which the net charge is reported (e.g. your buffer).",
                  0, 14, 0.1)],
    references=["Pace C.N. et al. (1995) How to measure and predict the molar absorption coefficient of a protein. "
                "Protein Sci 4:2411-2423.",
                "Gasteiger E. et al. (2005) Protein identification and analysis tools on the ExPASy server. In: The "
                "Proteomics Protocols Handbook, Humana Press, 571-607.",
                "Rice P., Longden I., Bleasby A. (2000) EMBOSS: the European Molecular Biology Open Software Suite. "
                "Trends Genet 16:276-277."],
    tags=["molecular weight", "pI", "isoelectric", "extinction", "A280", "composition", "ProtParam"]))


def _demo_tm():
    seq, truth = synth_seq.membrane_protein()
    return {"data": [("synthetic 6-TM channel", seq)], "truth": truth}


def _topology(seq, tms):
    """Positive-inside rule: compare K+R in odd vs even loops (loop 0 = N-terminal side)."""
    if not tms:
        return "no TM helices", 0, 0
    bounds = [0] + [x for s, e in tms for x in (s, e)] + [len(seq)]
    loops = [seq[bounds[k]:bounds[k + 1]] for k in range(0, len(bounds), 2)]
    kr = [sum(c in "KR" for c in lp[:25] + lp[-25:]) if len(lp) > 50 else sum(c in "KR" for c in lp) for lp in loops]
    even, odd = sum(kr[0::2]), sum(kr[1::2])
    return ("N-terminus cytoplasmic (inside)" if even >= odd else "N-terminus extracellular (outside)"), even, odd


def _run_tm(data, window, threshold, min_len):
    recs, truth = unpack(data)
    name, seq = records(recs)[0]
    seq = cs.clean(seq)
    tms, prof = cs.predict_tm(seq, window, threshold, min_len)
    res = Result(title=f"Hydropathy and TM helices: {name}")
    res.metric("TM helices predicted", len(tms), "", "Hydrophobic stretches above the threshold (split when longer "
               "than ~2 helices).")
    topo, even, odd = _topology(seq, tms)
    res.metric("Topology (positive-inside)", topo, "", f"K+R in N-side loops {even} vs other side {odd}: the side with "
               "more Lys/Arg is usually cytoplasmic (von Heijne 1992). A guess, not a proof.")
    x = np.arange(1, len(seq) + 1)
    ser = [series(x, prof, f"KD hydropathy (window {window})"),
           series([1, len(seq)], [threshold, threshold], "threshold", color="var(--warn)", dash=True),
           band(tms, len(seq), -2.5, "predicted TM", "var(--accent3)")]
    if truth.get("tm"):
        found, nt, npred, shift = cs.segment_overlap_scores(tms, truth["tm"])
        f1 = cs.residue_f1(cs.mask_from_segments(len(seq), tms), cs.mask_from_segments(len(seq), truth["tm"]))
        res.metric("Planted TM found", f"{found}/{nt}", "", "Planted TM segments covered >= 50 % by a prediction.")
        res.metric("Residue F1", f1, "", "Per-residue agreement between predicted and planted TM residues (1 = exact).")
        res.metric("Mean boundary shift", shift, "res", "Average |predicted - planted| start/end position of matched "
                                                        "helices.")
        ser.append(band(truth["tm"], len(seq), -3.5, "planted TM (truth)", "var(--accent2)"))
    res.plot("Kyte-Doolittle hydropathy", ser, "residue", "mean hydropathy",
             caption="Windowed hydropathy; bars underneath mark predicted (green) and planted (yellow) segments.")
    res.table("Predicted TM segments", ["kind", "start", "end", "length", "sequence"], segments_table(tms, seq, "TM"))
    res.note("**Reading it.** Peaks above ~1.6 with a 19-residue window are candidate membrane-spanning helices "
             "(about 20 hydrophobic residues span a 30 Å bilayer). Pore-lining helices of channels can be less "
             "hydrophobic and be missed; signal peptides and buried helices can be false hits.")
    return res


register(Tool(
    id="hydropathy_tm", title="Hydropathy plot and TM helices", area="Sequence", level="routine",
    summary="Kyte-Doolittle hydropathy profile, transmembrane helix prediction and positive-inside topology.",
    help="""**What it does.** Plots the windowed Kyte-Doolittle hydropathy along the sequence, calls transmembrane
(TM) helices where it stays above a threshold, and guesses which side the N-terminus faces from the positive-inside
rule.

**When to use it.** First look at a membrane protein (ion channels, receptors, transporters): how many TM helices,
where the loops are, which loops are cytoplasmic.

**How it works.** `H(i) = mean KD value over a window centred on i` (19 residues ~ one membrane-spanning helix).
Runs with H > threshold (1.6, Kyte & Doolittle 1982) and >= `min_len` residues are TM helices; runs longer than ~2
helices are split. Topology: the loops with more Lys + Arg are predicted cytoplasmic (von Heijne 1992).

**Pitfalls.** Simple and transparent but less accurate than trained predictors (TMHMM, DeepTMHMM, Phobius):
amphipathic or pore-lining helices (with polar residues facing the pore) may fall below the threshold; signal
peptides look like TM helices; re-entrant pore loops (as in K+ channels) are not handled.

**On the demo data.** A synthetic channel-like protein with six planted 21-residue TM helices (aromatic belt
residues at each end), a pore loop with the TVGYGD filter between TM5 and TM6, and positive-inside loops.""",
    input_kind="fasta", run=_run_tm, demo=_demo_tm, input_help=FASTA_HELP + " The first sequence is analysed.",
    params=[Param("window", "Window", "int", 19, "Residues averaged per point. 19 ~ one TM helix; 7-11 shows "
                  "surface-exposed regions better.", 5, 41, 2, unit="res"),
            Param("threshold", "TM threshold", "float", 1.6, "Mean hydropathy above which a stretch is called a TM "
                  "helix (1.6 for a 19-residue window, Kyte & Doolittle 1982).", 0.5, 3.0, 0.1),
            Param("min_len", "Minimum length", "int", 15, "Shortest stretch accepted as a TM helix.", 8, 30, 1,
                  unit="res")],
    references=["Kyte J., Doolittle R.F. (1982) A simple method for displaying the hydropathic character of a protein. "
                "J Mol Biol 157:105-132.",
                "von Heijne G. (1992) Membrane protein structure prediction: hydrophobicity analysis and the "
                "positive-inside rule. J Mol Biol 225:487-494."],
    tags=["membrane", "transmembrane", "hydrophobicity", "topology", "ion channel"]))
