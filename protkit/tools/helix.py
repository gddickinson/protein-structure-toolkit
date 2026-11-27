"""Ion-channel tools (2): hydrophobic moment and amphipathic helices (with a helical wheel)."""
from __future__ import annotations

import numpy as np

from .. import synth_seq
from ..core_helix import classify_window, moment, moment_profile
from ..core_seq import clean, segments, segment_overlap_scores
from ..draw import helical_wheel
from ..registry import Param, Tool, register
from ..results import Result
from .common import band, records, segments_table, series, unpack
from .sequence import FASTA_HELP


def _demo():
    seq, truth = synth_seq.amphipathic_protein()
    return {"data": [("synthetic protein with an amphipathic helix", seq)], "truth": truth}


def _run(data, window, delta, mu_min):
    recs, truth = unpack(data)
    name, seq = records(recs)[0]
    seq = clean(seq)
    n = len(seq)
    if n < window:
        raise ValueError(f"sequence ({n} aa) is shorter than the window ({window})")
    mu, hm = moment_profile(seq, window, delta)
    starts = np.arange(n - window + 1)
    wmu = np.array([moment(seq[i:i + window], delta)[0] for i in starts])
    wh = np.array([moment(seq[i:i + window], delta)[1] for i in starts])
    amph = (wmu >= mu_min) & ~((wh >= 0.42) & (wmu < 0.3))
    cover = np.zeros(n, bool)
    for i in np.nonzero(amph)[0]:
        cover[i:i + window] = True
    segs = segments(cover, window)
    best = int(np.argmax(np.where(amph, wmu, -1))) if amph.any() else int(np.argmax(wmu))
    bmu, bh, face = moment(seq[best:best + window], delta)
    res = Result(title=f"Hydrophobic moment: {name}")
    res.metric("Max muH", float(bmu), "", "Largest hydrophobic moment per residue over all windows (Eisenberg scale; "
               "> ~0.4 is strongly amphipathic).")
    res.metric("Best window", f"{best + 1}-{best + window}", "", "Window with the largest moment among amphipathic "
                                                                 "ones.")
    res.metric("<H> of best window", float(bh), "", "Mean hydrophobicity of that window.")
    res.metric("Class", classify_window(bmu, bh, mu_min), "", "Heuristic reading of (<H>, muH): amphipathic = one "
               "hydrophobic face; TM-like = uniformly hydrophobic; thresholds are this toolkit's choices in the spirit "
               "of the Eisenberg plot.")
    if truth.get("amphipathic"):
        found, nt, _, shift = segment_overlap_scores(segs, truth["amphipathic"])
        res.metric("Planted amphipathic helix found", f"{found}/{nt}", "", "Planted 18-residue amphipathic helix "
                   "covered >= 50 % by a predicted segment.")
        tm = truth["tm"][0]
        tm_amph = cover[tm[0]:tm[1]].mean()
        res.metric("TM helix called amphipathic", f"{100 * tm_amph:.0f} %", "", "Share of the planted, uniformly "
                   "hydrophobic TM helix wrongly covered by amphipathic windows (should be low).")
    x = np.arange(1, n + 1)
    ser = [series(x, mu, f"muH (window {window})"), series(x, hm, "<H>", color="var(--accent2)"),
           series([1, n], [mu_min, mu_min], "amphipathic threshold", color="var(--mute)", dash=True),
           band(segs, n, -0.6, "amphipathic segments", "var(--accent3)")]
    if truth.get("amphipathic"):
        ser.append(band(truth["amphipathic"], n, -0.9, "planted (truth)", "#ff8f6b"))
    res.plot("Moment and hydrophobicity along the sequence", ser, "residue (window centre)", "Eisenberg units")
    cls = np.array([classify_window(m, h, mu_min) for m, h in zip(wmu, wh)])
    res.plot("Eisenberg plot (every window)", [series(wh[cls == c], wmu[cls == c], c, "scatter") for c in
                                               sorted(set(cls))], "<H> (mean hydrophobicity)", "muH (moment)",
             caption="Amphipathic (one hydrophobic face) windows sit high on muH; TM-like (uniformly hydrophobic) "
             "windows far right with low muH.")
    res.image("Helical wheel (best window)", helical_wheel(seq[best:best + window], delta, face_deg=face),
              f"Residues {best + 1}-{best + window} placed every {delta:g} deg; yellow = hydrophobic, blue = polar; "
              "the arrow points to the hydrophobic face.")
    res.table("Amphipathic segments", ["kind", "start", "end", "length", "sequence"],
              segments_table(segs, seq, "amphipathic"))
    res.note("**Reading it.** An amphipathic helix has one hydrophobic face: it can lie on a membrane surface (like "
             "the amphipathic helices that couple membrane tension to gating in mechanosensitive channels), line a "
             "pore with its polar face, or pack in an oligomer interface.")
    return res


register(Tool(
    id="helix_moment", title="Hydrophobic moment and helical wheel", area="Ion channels", level="advanced",
    summary="Find amphipathic helices with the Eisenberg hydrophobic moment; Eisenberg plot and helical wheel.",
    help="""**What it does.** Measures, for every window of a sequence, how one-sided its hydrophobicity would be if
the window formed an alpha helix (the hydrophobic moment), finds amphipathic segments and draws the best one as a
helical wheel.

**When to use it.** Spotting membrane-surface (interfacial) helices, pore-lining helices with a polar face,
coiled-coil or oligomerisation helices, antimicrobial peptides; designing mutations that change a helix's face.

**How it works.** With hydrophobicities h_n (Eisenberg consensus scale) and the helical turn delta = 100 deg per
residue, `muH = |sum_n h_n (cos n delta, sin n delta)| / N` (Eisenberg, Weiss & Terwilliger 1982). <H> is the
mean hydrophobicity. Windows with muH >= threshold that are not uniformly hydrophobic (<H> >= 0.42 and muH < 0.3,
TM-like) are amphipathic; their union gives segments.

**Pitfalls.** The calculation assumes the window is helical: check secondary structure (prediction or structure).
The class boundaries used here are simple heuristics, not the original Eisenberg plot boundaries. Use delta = 160-180
deg to look for beta-strand amphipathicity instead.

**On the demo data.** A sequence with a designed 18-residue amphipathic helix (hydrophobic residues placed where
cos(n x 100 deg) > 0.3) and a separate, uniformly hydrophobic TM helix that should not be called amphipathic.""",
    input_kind="fasta", run=_run, demo=_demo, input_help=FASTA_HELP + " The first sequence is analysed.",
    params=[Param("window", "Window", "int", 18, "Residues per window (18 = five helical turns, Eisenberg's choice; "
                  "11 for short helices).", 7, 30, 1, unit="res"),
            Param("delta", "Angle per residue", "float", 100.0, "Rotation between consecutive residues: 100 deg for an "
                  "alpha helix, 120 for 3-10, ~170 for a beta strand.", 80, 180, 5, unit="deg"),
            Param("mu_min", "Amphipathic threshold", "float", 0.35, "Minimum muH per residue for a window to count as "
                  "amphipathic.", 0.1, 1.0, 0.05)],
    references=["Eisenberg D., Weiss R.M., Terwilliger T.C. (1982) The helical hydrophobic moment: a measure of the "
                "amphiphilicity of a helix. Nature 299:371-374.",
                "Eisenberg D., Schwarz E., Komaromy M., Wall R. (1984) Analysis of membrane and surface protein "
                "sequences with the hydrophobic moment plot. J Mol Biol 179:125-142."],
    tags=["amphipathic", "helical wheel", "hydrophobic moment", "Eisenberg", "membrane surface"]))
