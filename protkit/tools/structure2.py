"""Structure tools (2): secondary structure (simplified DSSP), contact / distance maps, solvent accessibility."""
from __future__ import annotations

import numpy as np

from .. import draw
from ..core_dssp import assign, q3_accuracy, ss_segments, to_q3
from ..core_geom import contact_order, contacts, distance_matrix
from ..core_msa import roc_auc
from ..core_pore import vdw_radii
from ..core_sasa import residue_sasa, shrake_rupley
from ..registry import Param, Tool, register
from ..results import Result
from .common import backbone, labels, series, structure, trace_image, unpack
from .structure import PDB_HELP, demo_structure

SS_COL = {"H": (255, 90, 120), "G": (255, 160, 90), "E": (255, 207, 61), "B": (255, 230, 140), "T": (122, 168, 255),
          "-": (150, 160, 180)}


def _demo_ss():
    s, t = demo_structure()
    return {"data": s, "truth": t}


def _run_ss(data, energy_cutoff):
    s, truth = unpack(data)
    s = structure(s)
    rl, N, CA, C, O, CB = backbone(s)
    if np.isnan(O).any() or np.isnan(N).any():
        raise ValueError("secondary structure needs full backbone atoms (N, CA, C, O) for every residue")
    seq = "".join(r["aa"] for r in rl)
    ss, hb = assign(N, CA, C, O, seq, [r["chain"] for r in rl], energy_cutoff)
    q3 = to_q3(ss)
    n = len(ss)
    res = Result(title="Secondary structure (simplified DSSP)")
    res.metric("Helix (H+G)", 100 * q3.count("H") / n, "%", "Residues in alpha (H) or 3-10 (G) helices.")
    res.metric("Strand (E+B)", 100 * q3.count("E") / n, "%", "Residues in beta ladders (E) or isolated bridges (B).")
    res.metric("Backbone H-bonds", int(hb.sum()), "", f"C=O...H-N pairs with energy below {energy_cutoff:g} kcal/mol.")
    if truth.get("q3"):
        res.metric("Q3 vs design", q3_accuracy(q3, truth["q3"]), "", "Fraction of residues whose 3-state class "
                   "(helix / strand / coil) matches the designed secondary structure. Helix ends are designed as "
                   "helix but DSSP needs i -> i+4 H-bonds on both sides, so ends count as errors.")
    segs = [x for x in ss_segments(q3) if x[0] != "C"]
    lab = labels(rl)
    res.table("Elements", ["type", "from", "to", "length"],
              [["helix" if t == "H" else "strand", lab[a], lab[b - 1], b - a] for t, a, b in segs])
    lines = [f"{'DSSP-like':<10} {ss[k:k + 60]}\n{'sequence':<10} {seq[k:k + 60]}" +
             (f"\n{'designed':<10} {truth['q3'][k:k + 60]}" if truth.get("q3") else "") + "\n"
             for k in range(0, n, 60)]
    res.note("```\n" + "\n".join(lines) + "```\nH alpha helix, G 3-10 helix, E strand, B bridge, T turn, - coil.")
    x = np.arange(1, n + 1)
    code = {"H": 2, "G": 1.5, "E": -2, "B": -1.5, "T": 0.5, "-": 0}
    ser = [series(x, [code[c] for c in ss], "assigned (H=2, G=1.5, T=0.5, E=-2)", "step")]
    if truth.get("q3"):
        ser.append(series(x, [{"H": 2, "E": -2}.get(c, 0) - 0.15 for c in truth["q3"]], "designed (offset)", "step",
                          "var(--accent2)"))
    res.plot("Secondary structure along the chain", ser, "residue (file order)", "class")
    res.image("Trace coloured by secondary structure", trace_image(rl, CA, np.array([SS_COL[c] for c in ss], np.uint8),
                                                                   "red helix, yellow strand, blue turn, grey coil"),
              "C-alpha trace coloured by the assigned class.")
    E = hb.astype(float)
    res.image("H-bond map (acceptor C=O i, donor N-H j)", E, "Helices give a line at j = i + 4; antiparallel "
              "strands give lines perpendicular to the diagonal.", cmap="fire")
    return res


register(Tool(
    id="secondary_structure", title="Secondary structure from geometry (DSSP-like)", area="Structure",
    level="routine",
    summary="Assign helices, strands and turns from backbone hydrogen bonds (simplified Kabsch-Sander DSSP).",
    help="""**What it does.** Assigns secondary structure to every residue of a structure from its backbone
hydrogen bonds: alpha helix (H), 3-10 helix (G), strand (E), isolated bridge (B), turn (T) or coil (-).

**When to use it.** Annotating a structure or model, checking which residues of a channel's pore-lining segment
are helical, comparing predicted and observed secondary structure.

**How it works.** The amide H is placed 1.0 Å from N opposite the previous C=O. Each C=O(i)...H-N(j) pair gets the
Kabsch-Sander electrostatic energy `E = 0.084 x 332 x (1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN)` kcal/mol; an H-bond is
E < -0.5. Two consecutive i -> i+4 turns start an alpha helix (residues i+1..i+4), two i -> i+3 turns a 3-10
helix; bridges are pairs of H-bond patterns between residues i and j (parallel or antiparallel); two or more
adjacent bridges form a ladder (E).

**Pitfalls.** Simplified: no pi-helices, no bulge merging, no bend class; results can differ from the real DSSP
at element ends. Needs N, CA, C and O for all residues (CA-only models cannot be assigned).

**On the demo data.** The bundle (four ideal helices) and the hairpin (two strands with a type I' turn), whose
designed classes give the Q3 score.""",
    input_kind="pdb", run=_run_ss, demo=_demo_ss, input_help=PDB_HELP + " Needs backbone N, CA, C, O.",
    params=[Param("energy_cutoff", "H-bond energy cutoff", "float", -0.5, "Kabsch-Sander energy below which a C=O ... "
                  "H-N pair counts as a hydrogen bond (DSSP uses -0.5).", -3.0, -0.1, 0.1, unit="kcal/mol")],
    references=["Kabsch W., Sander C. (1983) Dictionary of protein secondary structure: pattern recognition of "
                "hydrogen-bonded and geometrical features. Biopolymers 22:2577-2637."],
    tags=["DSSP", "helix", "strand", "hydrogen bond", "Q3"]))


def _demo_contacts():
    s, t = demo_structure()
    return {"data": s.select(s.chain == "A"), "truth": {"helix": t["helix"]}}


def _run_contacts(data, atom, cutoff, min_sep):
    s, truth = unpack(data)
    s = structure(s)
    rl, N, CA, C, O, CB = backbone(s)
    X = CA if atom == "CA" else CB
    D = distance_matrix(X)
    pairs = contacts(D, cutoff, min_sep)
    L = len(rl)
    res = Result(title=f"Contact map ({atom} < {cutoff:g} Å)")
    res.metric("Residues", L, "", "Protein residues in the file.")
    res.metric("Contacts", len(pairs), "", f"Residue pairs with {atom}-{atom} distance < cutoff and |i-j| >= "
                                           f"{min_sep}.")
    res.metric("Contacts per residue", 2 * len(pairs) / max(L, 1), "", "Average number of partners.")
    res.metric("Relative contact order", contact_order(pairs, L), "", "Mean sequence separation of contacts / L "
               "(Plaxco et al. 1998); higher values correlate with slower folding.")
    if truth.get("helix") is not None:
        h = truth["helix"]
        nh = int(h.max()) + 1
        M = np.zeros((nh, nh), int)
        for i, j in pairs:
            if h[i] != h[j]:
                M[h[i], h[j]] += 1
                M[h[j], h[i]] += 1
        adj = {(k, (k + 1) % nh) for k in range(nh)}
        found = {(a, b) for a in range(nh) for b in range(a + 1, nh) if M[a, b] > 0}
        designed = {(min(a, b), max(a, b)) for a, b in adj}
        res.metric("Adjacent helix pairs in contact", f"{len(found & designed)}/{len(designed)}", "", "Neighbouring "
                   "helices of the designed bundle should touch; diagonal pairs are ~14 Å apart.")
        res.table("Contacts between helices", ["helix"] + [f"H{k + 1}" for k in range(nh)],
                  [[f"H{a + 1}"] + M[a].tolist() for a in range(nh)])
    res.image("Distance matrix", D, f"{atom}-{atom} distances (dark = close). Helices give a broad diagonal band; "
              "packed helices give off-diagonal stripes.", cmap="viridis", vmin=0, vmax=min(40, float(np.nanmax(D))))
    cm = (np.nan_to_num(D, nan=99) < cutoff).astype(float)
    res.image("Contact map", cm, "White = contact. Antiparallel helix/strand pairs run perpendicular to the diagonal, "
              "parallel ones run along it.", cmap="gray", vmin=0, vmax=1)
    lab = labels(rl)
    res.plot("Contacts per residue", [series(np.arange(1, L + 1), np.bincount([i for p in pairs for i in p],
                                                                               minlength=L), "contacts", "bar")],
             "residue", "count", caption="Buried core residues have many long-range contacts.")
    res.table("Contacts", ["residue i", "residue j", "distance (Å)", "separation"],
              [[lab[i], lab[j], round(float(D[i, j]), 2), j - i] for i, j in sorted(pairs)])
    return res


register(Tool(
    id="contact_map", title="Contact map and distance matrix", area="Structure", level="routine",
    summary="Residue-residue distances (CA or CB), contacts below a cutoff, contact order.",
    help="""**What it does.** Computes the distance between every pair of residues and marks pairs closer than a
cutoff as contacts; summarises them (contacts per residue, contact order) and draws both maps.

**When to use it.** Seeing the fold topology at a glance, comparing with coevolution predictions (contacts are what
DCA predicts), finding inter-domain or inter-helix packing, choosing crosslinking or FRET pairs.

**How it works.** Euclidean distances between C-alpha or C-beta atoms (C-alpha for Gly); contact if d < cutoff and
|i - j| >= minimum separation. Relative contact order = mean |i - j| over contacts / L (Plaxco et al. 1998).
8 Å between C-beta atoms is the CASP / coevolution standard.

**Pitfalls.** Residue indices follow file order; chain breaks and multiple chains are concatenated. C-beta contacts
are a proxy for side-chain contacts.

**On the demo data.** Chain A of the demo: an up-down four-helix bundle where each helix packs against its two
neighbours but not the diagonal one.""",
    input_kind="pdb", run=_run_contacts, demo=_demo_contacts, input_help=PDB_HELP,
    params=[Param("atom", "Atom", "choice", "CB", "CB (C-beta; CA for Gly) follows side chains; CA follows the "
                  "backbone.", choices=["CB", "CA"]),
            Param("cutoff", "Contact cutoff", "float", 8.0, "Distance below which two residues are in contact.", 3, 20,
                  0.5, unit="Å"),
            Param("min_sep", "Minimum separation", "int", 6, "Skip pairs closer in sequence (6 = ignore helical "
                  "i/i+4 neighbours; 12 or 24 for long-range contacts only).", 1, 48, 1, unit="res")],
    references=["Plaxco K.W., Simons K.T., Baker D. (1998) Contact order, transition state placement and the refolding "
                "rates of single domain proteins. J Mol Biol 277:985-994."],
    tags=["contacts", "distance matrix", "topology", "contact order"]))


def _demo_sasa():
    s, t = demo_structure()
    return {"data": s.select(s.chain == "A"), "truth": {"core": t["core"]}}


def _run_sasa(data, probe, n_points):
    s, truth = unpack(data)
    s = structure(s)
    prot = s.select(s.is_protein)
    rl = prot.residues()
    radii = vdw_radii(prot.element)
    tot, iso, rel = residue_sasa(prot.xyz, radii, rl, probe, n_points)
    res = Result(title="Solvent-accessible surface (Shrake-Rupley)")
    res.metric("Total SASA", float(tot.sum()), "Å²", f"Sum over protein atoms (probe radius {probe:g} Å).")
    res.metric("Buried residues (< 20 %)", int((rel < 0.2).sum()), "", "Residues with less than 20 % of their "
               "isolated-residue surface exposed.")
    res.metric("Exposed residues (> 50 %)", int((rel > 0.5).sum()), "", "Residues more than half exposed.")
    one = shrake_rupley(np.zeros((1, 3)), np.array([1.7]), probe, n_points)[0]
    res.metric("Single-sphere check", 100 * abs(one / (4 * np.pi * (1.7 + probe) ** 2) - 1), "% error",
               "An isolated carbon must give exactly 4 pi (r + probe)^2; dot sampling error shows here.")
    if truth.get("core") is not None and len(truth["core"]) == len(rel):
        res.metric("AUC core vs surface", roc_auc(-rel, truth["core"]), "", "How well low exposure identifies the "
                   "designed hydrophobic core residues (1 = perfect).")
        res.metric("Mean exposure core / surface", f"{rel[truth['core']].mean():.2f} / "
                                                   f"{rel[~truth['core']].mean():.2f}",
                   "", "Relative exposure of designed core vs other residues.")
    x = np.arange(1, len(rl) + 1)
    ser = [series(x, rel, "relative exposure", "bar")]
    if truth.get("core") is not None:
        ser.append(series(x[truth["core"]], rel[truth["core"]], "designed core", "scatter", "var(--accent2)"))
    res.plot("Relative exposure per residue", ser, "residue", "SASA / isolated SASA",
             caption="Relative exposure = SASA in the structure / SASA of the same atoms alone.")
    CA = prot.atom_coords("CA", rl)
    res.image("Trace coloured by exposure", trace_image(rl, CA, draw.cmap_colours(np.clip(rel, 0, 1), "viridis", 0, 1),
                                                        "dark = buried, yellow = exposed"), "")
    lab = labels(rl)
    res.table("Per residue", ["residue", "SASA (Å²)", "isolated (Å²)", "relative"],
              [[lab[k], round(float(tot[k]), 1), round(float(iso[k]), 1), round(float(rel[k]), 3)]
               for k in range(len(rl))])
    res.note("**Reading it.** Hydrophobic residues on the surface can mark binding interfaces (or membrane-facing "
             "surfaces in channels); buried polar residues are often functional. Variants at buried positions tend "
             "to destabilise the fold.")
    return res


register(Tool(
    id="sasa", title="Solvent accessibility (Shrake-Rupley)", area="Structure", level="routine",
    summary="Accessible surface area per atom and residue with the rolling-probe dot method; buried vs exposed.",
    help="""**What it does.** Measures how much of each residue's surface a water molecule (probe sphere) can touch,
and classifies residues as buried or exposed.

**When to use it.** Finding the hydrophobic core and surface patches, judging whether a variant site is buried,
choosing surface residues for labelling (cysteine scanning, fluorophores), interpreting HDX or crosslinking data.

**How it works.** Each atom is a sphere of radius r_vdw + probe (1.4 Å = water); n points spread evenly on it
(Fibonacci lattice) are tested against neighbouring spheres (k-d tree). `SASA_i = 4 pi (r_i + probe)^2 x
fraction of free points` (Shrake & Rupley 1973). Relative exposure = residue SASA in the protein / SASA of the same
atoms alone.

**Pitfalls.** Dot sampling has ~1 % noise (more points = smoother). Radii sets differ between programs, so
absolute values differ by a few %. Missing atoms (or this toolkit's simplified side chains) change the numbers;
relative exposure is the more robust quantity.

**On the demo data.** Chain A of the demo bundle, whose residues facing the bundle axis were designed hydrophobic
(the core): their exposure should be lowest.""",
    input_kind="pdb", run=_run_sasa, demo=_demo_sasa, input_help=PDB_HELP + " Protein atoms only are used.",
    params=[Param("probe", "Probe radius", "float", 1.4, "Radius of the solvent probe (1.4 Å = water).", 0.0, 5.0,
                  0.1, unit="Å"),
            Param("n_points", "Dots per atom", "int", 96, "Sampling points per atomic sphere; more = more precise and "
                  "slower.", 16, 960, 16)],
    references=["Shrake A., Rupley J.A. (1973) Environment and exposure to solvent of protein atoms. Lysozyme and "
                "insulin. J Mol Biol 79:351-371.",
                "Lee B., Richards F.M. (1971) The interpretation of protein structures: estimation of static "
                "accessibility. J Mol Biol 55:379-400."],
    tags=["SASA", "accessibility", "buried", "surface", "core"]))
