"""Structure tools: PDB summary (with radius of gyration), superposition / RMSD / TM-score, Ramachandran plot."""
from __future__ import annotations

from functools import cache

import numpy as np

from .. import draw, synth_struct
from ..core_geom import (backbone_dihedrals, chain_breaks, core_superpose, gyration_shape, radius_of_gyration,
                         rama_region, rmsd, rotation_angle, superpose, tm_score)
from ..core_seq import residue_f1
from ..registry import Param, Tool, register
from ..results import Result
from .common import backbone, chain_colours, labels, series, structure, trace_image, unpack

PDB_HELP = ("PDB (.pdb/.ent) or mmCIF (.cif) coordinates, e.g. from the PDB, AlphaFold DB or your own model. "
            "Only the first MODEL and the first alternate location are used.")


@cache
def demo_structure():
    return synth_struct.demo_protein()


def _demo_summary():
    s, t = demo_structure()
    return {"data": s, "truth": {"breaks": 3, "chains": 3}}


def _run_summary(data, atoms):
    s, truth = unpack(data)
    s = structure(s)
    res_list, N, CA, C, O, CB = backbone(s)
    gaps = chain_breaks(res_list, CA)
    het = sorted(set(s.resname[(s.record == "HETATM") & (s.resname != "HOH")].tolist()))
    sel = s.is_protein if atoms == "all protein atoms" else (s.name == "CA") & s.is_protein
    xyz = s.xyz[sel]
    rg = radius_of_gyration(xyz)
    shape = gyration_shape(xyz)
    n_res = len(res_list)
    dmax = float(np.max(np.linalg.norm(xyz[:, None] - xyz[None], axis=-1))) if len(xyz) <= 4000 else float("nan")
    res = Result(title=f"Structure summary{': ' + s.title if s.title else ''}")
    res.metric("Chains", len(s.chains()), "", "Distinct chain identifiers (protein and others).")
    res.metric("Residues", n_res, "", "Protein residues (standard amino acids, MSE counted as Met).")
    res.metric("Atoms", len(s), "", "All ATOM/HETATM records kept (first model, first altloc).")
    res.metric("Radius of gyration", rg, "Å", "Root-mean-square distance of the selected atoms from their centre.")
    res.metric("Expected Rg if globular", 2.2 * n_res ** 0.38, "Å", "Skolnick et al. (1997): Rg ~ 2.2 N^0.38 Å for "
               "compact single domains. Much larger = elongated, multi-domain or partly unfolded.")
    res.metric("Max dimension", dmax, "Å", "Largest distance between two selected atoms.")
    res.metric("Shape anisotropy kappa2", shape["kappa2"], "", "0 = sphere-like, 1 = rod-like (from the gyration "
                                                               "tensor).")
    res.metric("Chain breaks", len(gaps), "", "Consecutive residues > 4.2 Å apart (CA) or with a numbering jump: "
               "missing loops in experimental structures.")
    if truth.get("breaks") is not None:
        res.metric("Designed breaks found", f"{len(gaps)}/{truth['breaks']}", "", "Unmodelled loops in the demo.")
    rows = []
    for ch in s.chains():
        rr = [r for r in res_list if r["chain"] == ch]
        nb = sum(1 for a, _ in gaps if res_list[a]["chain"] == ch)
        rows.append([ch, len(rr), f"{rr[0]['resseq']}-{rr[-1]['resseq']}" if rr else "", nb,
                     int(((s.chain == ch) & (s.record == "HETATM")).sum()), "".join(r["aa"] for r in rr)])
    res.table("Chains", ["chain", "residues", "numbering", "breaks", "HETATM atoms", "sequence"], rows)
    if het:
        res.note("**Ligands / hetero groups:** " + ", ".join(het))
    res.image("CA trace by chain", trace_image(res_list, CA, chain_colours(res_list), "colour = chain"),
              "Orthographic projection of the C-alpha trace (far = dimmer); gaps are not bridged.")
    bca = np.array([s.b[r["atoms"].get("CA", next(iter(r["atoms"].values())))] for r in res_list])
    res.plot("B-factor (or pLDDT) per residue", [series(np.arange(1, n_res + 1), bca, "CA B-factor", "line")],
             "residue (file order)", "B-factor", caption="Crystallographic B-factors measure mobility/disorder; "
             "AlphaFold files store pLDDT (confidence, 0-100) in this column instead.")
    return res


register(Tool(
    id="pdb_summary", title="Structure summary (PDB parser, Rg)", area="Structure", level="routine",
    summary="Read a PDB/mmCIF file: chains, residues, breaks, ligands, sequence, radius of gyration and shape.",
    help="""**What it does.** Parses a coordinate file with this toolkit's own reader and reports what is in it:
chains, residues and their numbering, missing segments (chain breaks), hetero groups, the sequence of each chain,
B-factors, and overall size and shape (radius of gyration, maximum dimension, anisotropy).

**When to use it.** First look at any structure or model before analysis; checking for missing loops before
docking or simulation; comparing compactness with what a globular protein of that length should have.

**How it works.** Fixed-column PDB parsing (ATOM/HETATM, MODEL/ENDMDL, alternate locations: first kept) or the
mmCIF `_atom_site` loop. `Rg = sqrt(mean |x_i - x_centre|^2)` over CA (or all) atoms; the gyration tensor's
eigenvalues give `kappa2 = 3/2 sum l^2 / (sum l)^2 - 1/2`. Breaks: consecutive CA > 4.2 Å apart or numbering jumps.

**Pitfalls.** Insertion codes, microheterogeneity and multiple models are simplified (first model/altloc only).
The globular Rg rule only applies to compact single-domain proteins.

**On the demo data.** A synthetic four-helix bundle (chain A, three unmodelled loops) plus a beta-hairpin (chain B),
built from ideal geometry with backbone, C-beta and one gamma atom per residue.""",
    input_kind="pdb", run=_run_summary, demo=_demo_summary, input_help=PDB_HELP,
    params=[Param("atoms", "Atoms for Rg", "choice", "CA", "Which atoms define size and shape: CA (one point per "
                  "residue, comparable between models) or all protein atoms.", choices=["CA", "all protein atoms"])],
    references=["Berman H.M. et al. (2000) The Protein Data Bank. Nucleic Acids Res 28:235-242.",
                "Skolnick J., Kolinski A., Ortiz A.R. (1997) MONSSTER: a method for folding globular proteins with a "
                "small number of distance restraints. J Mol Biol 265:217-241."],
    tags=["PDB", "mmCIF", "radius of gyration", "parser", "chains", "missing residues"]))


def _demo_super():
    exp, model, truth = synth_struct.model_pair()
    exp.models = [model]
    return {"data": exp, "truth": truth}


def _pairs(s, mode, chain_a, chain_b, atom):
    """Matched (P from the model, Q from the reference) by chain + residue number."""
    if mode == "two models" or (mode == "auto" and s.models):
        if not s.models:
            raise ValueError("the file has only one MODEL; use 'two chains' mode or add a second MODEL")
        ref, mob = s, s.models[0]
        map_ch = {c: c for c in ref.chains()}
    else:
        ch = s.chains()
        a = chain_a or (ch[0] if ch else "")
        b = chain_b or (ch[1] if len(ch) > 1 else "")
        if not b:
            raise ValueError("need two chains (or two MODELs) to compare")
        ref, mob = s.select(s.chain == a), s.select(s.chain == b)
        map_ch = {a: b}
    names = ["CA"] if atom == "CA" else ["N", "CA", "C", "O"]
    rr, rm = ref.residues(), mob.residues()
    idx_m = {(r["chain"], r["resseq"], r["icode"]): r for r in rm}
    P, Q, lab, owner = [], [], [], []
    for r in rr:
        m = idx_m.get((map_ch.get(r["chain"], r["chain"]), r["resseq"], r["icode"]))
        if not m:
            continue
        for n in names:
            if n in r["atoms"] and n in m["atoms"]:
                Q.append(ref.xyz[r["atoms"][n]])
                P.append(mob.xyz[m["atoms"][n]])
                owner.append(len(lab))
        lab.append(f"{r['chain']}:{r['aa']}{r['resseq']}")
    if len(P) < 3:
        raise ValueError("fewer than 3 matching atoms: residue numbering of the two structures must agree")
    return np.array(P), np.array(Q), lab, np.array(owner)


def _run_super(data, mode, chain_a, chain_b, atom, core_cutoff):
    s, truth = unpack(data)
    s = structure(s)
    P, Q, lab, owner = _pairs(s, mode, chain_a, chain_b, atom)
    r_all, P_all, R_all, _ = superpose(P, Q)
    core, Pm, R, t = core_superpose(P, Q, core_cutoff)
    per = np.array([np.linalg.norm(Pm[owner == k] - Q[owner == k], axis=1).mean() for k in range(len(lab))])
    caP = np.array([Pm[owner == k].mean(0) for k in range(len(lab))])
    caQ = np.array([Q[owner == k].mean(0) for k in range(len(lab))])
    tm, _ = tm_score(caP, caQ)
    gdt = float(np.mean([(per <= c).mean() for c in (1, 2, 4, 8)]))
    res = Result(title="Superposition and RMSD")
    res.metric("Matched residues", len(lab), "", "Residues present in both structures (same chain/number).")
    res.metric("RMSD (all)", r_all, "Å", f"Root-mean-square deviation of matched {atom} atoms after the optimal "
               "(Kabsch) superposition on all of them.")
    res.metric("RMSD (core)", rmsd(Pm[core], Q[core]), "Å", f"After iterative refitting on atoms deviating < "
               f"{core_cutoff:g} Å: the rigid core, robust to one moved domain or loop.")
    res.metric("Core fraction", core.mean(), "", "Share of matched atoms in the core.")
    res.metric("TM-score", tm, "", "Zhang & Skolnick (2004): 1 = identical, > 0.5 = same fold, < 0.2 = unrelated. "
               "Length-normalised, so less sensitive to a few large deviations than RMSD.")
    res.metric("GDT_TS", 100 * gdt, "", "Mean % of residues within 1, 2, 4 and 8 Å after the core superposition "
               "(CASP-style, single superposition).")
    if "moved_residues" in truth:
        moved_pred = per > core_cutoff
        res.metric("Moved helix F1", residue_f1(moved_pred, truth["moved_residues"]), "", "Agreement between residues "
                   "outside the core and the helix that was swung in the simulated model.")
        res.metric("Rotation error", rotation_angle(R @ truth["R"]), "deg", "Angle between the recovered rotation and "
                   "the true rigid rotation applied to the model.")
        res.metric("Noise added (sd per coord.)", truth["noise"], "Å", "Only the model was perturbed, so the "
                   "expected core RMSD is about sqrt(3) x noise = %.2f Å." % (np.sqrt(3) * truth["noise"]))
    cols = draw.cmap_colours(np.clip(per, 0, 6), "magma", 0, 6)
    ref_cols = np.tile(np.array([[90, 120, 200]], np.uint8), (len(lab), 1))
    img = draw.scene([(caQ, ref_cols), (caP, cols)], title="blue = reference, model coloured by deviation")
    res.image("Superposed structures", img, "Reference C-alpha trace (blue) and the superposed model coloured by "
              "per-residue deviation (dark = close, bright = > 6 Å).")
    x = np.arange(1, len(lab) + 1)
    ser = [series(x, per, "deviation after core fit", "bar"),
           series([1, len(lab)], [core_cutoff, core_cutoff], "core cutoff", color="var(--warn)", dash=True)]
    res.plot("Per-residue deviation", ser, "matched residue", "Å")
    res.table("Per residue", ["residue", "deviation (Å)", "in core"],
              [[lab[k], round(float(per[k]), 2), bool(per[k] < core_cutoff)] for k in range(len(lab))])
    res.note("**Reading it.** A low core RMSD with a high global RMSD means most of the model is right but a domain, "
             "helix or loop sits differently: look at where the deviation plot rises. For predicted models compare "
             "this with the pLDDT/PAE confidence (alphafold_confidence).")
    return res


register(Tool(
    id="superpose", title="Superposition, RMSD and TM-score", area="Structure", level="routine",
    summary="Kabsch superposition of a model on a reference: global and core RMSD, TM-score, GDT_TS, per-residue "
            "deviation.",
    help="""**What it does.** Optimally superposes two structures of the same protein (two MODELs in one file, or two
chains) and measures how different they are, overall and residue by residue.

**When to use it.** Comparing a predicted model (AlphaFold, homology model) with an experimental structure,
open vs closed states of a channel, subunits of an oligomer, or frames of a simulation.

**How it works.** Residues are matched by chain and number. The Kabsch algorithm finds the rotation R minimising
`sum |R p_i + t - q_i|^2` from the SVD of the covariance matrix (with a reflection check). The core fit repeats the
superposition on atoms deviating < cutoff until stable. TM-score `= (1/L) sum 1 / (1 + (d_i/d0)^2)`,
`d0 = 1.24 (L - 15)^(1/3) - 1.8`, maximised over superpositions seeded from fragments (simplified TM-score search).

**Pitfalls.** RMSD is dominated by the worst parts (a floppy terminus can double it): look at the core RMSD and
the per-residue plot. Residue numbering must agree (renumber first if not). This is not a structural aligner: it
does not find correspondences between different proteins (use TM-align for that).

**On the demo data.** A synthetic four-helix bundle and a "model" of it: 0.4 Å Gaussian noise on every coordinate,
the last helix swung 25 degrees about a hinge, then a random rigid rotation and translation.""",
    input_kind="pdb", run=_run_super, demo=_demo_super,
    input_help="One PDB/mmCIF file holding both structures: MODEL 1 = reference, MODEL 2 = model; or two chains.",
    params=[Param("mode", "Compare", "choice", "auto", "two models = MODEL 1 vs MODEL 2 (all chains); two chains = "
                  "chain A vs chain B of the first model; auto = models if present.",
                  choices=["auto", "two models", "two chains"]),
            Param("chain_a", "Reference chain", "str", "", "For 'two chains': reference chain id (empty = first)."),
            Param("chain_b", "Mobile chain", "str", "", "For 'two chains': chain to move (empty = second)."),
            Param("atom", "Atoms", "choice", "CA", "CA = one atom per residue (standard); backbone = N, CA, C, O.",
                  choices=["CA", "backbone"]),
            Param("core_cutoff", "Core cutoff", "float", 2.0, "Atoms deviating less than this after fitting define the "
                  "rigid core.", 0.5, 10, 0.5, unit="Å")],
    references=["Kabsch W. (1976) A solution for the best rotation to relate two sets of vectors. Acta Cryst A "
                "32:922-923.",
                "Zhang Y., Skolnick J. (2004) Scoring function for automated assessment of protein structure "
                "template quality. Proteins 57:702-710.",
                "Zemla A. (2003) LGA: a method for finding 3D similarities in protein structures. Nucleic Acids Res "
                "31:3370-3374."],
    tags=["RMSD", "Kabsch", "TM-score", "GDT", "model quality", "AlphaFold"]))


def _demo_rama():
    s, t = demo_structure()
    return {"data": s, "truth": t}


def _run_rama(data, show):
    s, truth = unpack(data)
    s = structure(s)
    rl, N, CA, C, O, CB = backbone(s)
    phi, psi, _ = backbone_dihedrals(N, CA, C)
    chains = np.array([r["chain"] for r in rl])
    same = np.concatenate([[False], chains[1:] == chains[:-1]])
    phi = np.where(same, phi, np.nan)
    psi = np.where(np.concatenate([chains[1:] == chains[:-1], [False]]), psi, np.nan)
    reg = [rama_region(a, b) for a, b in zip(phi, psi)]
    ok = np.isfinite(phi) & np.isfinite(psi)
    gly = np.array([r["aa"] == "G" for r in rl])
    res = Result(title="Ramachandran plot")
    res.metric("Residues with phi and psi", int(ok.sum()), "", "Termini and residues next to chain breaks are skipped.")
    nong = ok & ~gly
    core = np.isin(reg, ["alpha-R", "beta / PPII"]) & nong
    res.metric("In alpha/beta regions", 100 * core.sum() / max(nong.sum(), 1), "%", "Non-Gly residues inside the "
               "broad alpha-R or beta/PPII boxes; well-refined structures have > 95 % in favoured regions.")
    res.metric("alpha-L (non-Gly)", int(((np.array(reg) == "alpha-L") & nong).sum()), "", "Left-handed helix region: "
               "common for Gly and Asn/Asp, unusual otherwise.")
    res.metric("Other (possible outliers)", int(((np.array(reg) == "other") & nong).sum()), "", "Non-Gly residues "
               "outside all boxes: check the density / model.")
    if "phi" in truth:
        m = ok & np.isfinite(truth["phi"]) & np.isfinite(truth["psi"])
        d = np.abs((np.concatenate([phi[m] - truth["phi"][m], psi[m] - truth["psi"][m]]) + 180) % 360 - 180)
        res.metric("Dihedral error vs design", float(d.mean()), "deg", "Mean |measured - designed| phi/psi over the "
                   "synthetic residues (checks the dihedral code; ideal ~0).")
    frame = series([-180, 180, -180, 180], [-180, -180, 180, 180], "", "scatter", "transparent")
    ser = [frame]
    for name, col in (("alpha-R", "var(--accent)"), ("beta / PPII", "var(--accent3)"), ("alpha-L", "var(--accent2)"),
                      ("other", "#ff5c7a")):
        m = ok & (np.array(reg) == name) & (~gly if show == "non-Gly" else True)
        ser.append(series(phi[m], psi[m], name, "scatter", col))
    if show == "all":
        ser.append(series(phi[ok & gly], psi[ok & gly], "Gly", "scatter", "#c6d4ee"))
    res.plot("phi / psi", ser, "phi (deg)", "psi (deg)", caption="Boxes: alpha-R (phi -160..-20, psi -120..50), "
             "beta/PPII (phi < -40, psi > 50), alpha-L (phi 20..120). Glycine is allowed almost everywhere.")
    lab = labels(rl)
    res.table("Residues outside alpha/beta (non-Gly)", ["residue", "phi", "psi", "region"],
              [[lab[i], round(float(phi[i]), 1), round(float(psi[i]), 1), reg[i]] for i in range(len(rl))
               if ok[i] and not gly[i] and reg[i] not in ("alpha-R", "beta / PPII")])
    res.table("All residues", ["residue", "phi", "psi", "region"],
              [[lab[i], round(float(phi[i]), 1) if ok[i] else None, round(float(psi[i]), 1) if ok[i] else None, reg[i]]
               for i in range(len(rl))])
    return res


register(Tool(
    id="ramachandran", title="Ramachandran plot (phi/psi)", area="Structure", level="routine",
    summary="Backbone dihedral angles of every residue, region classification and possible outliers.",
    help="""**What it does.** Computes the backbone torsions phi (C-N-CA-C) and psi (N-CA-C-N) of each residue and
plots them against each other: helices cluster near (-60, -45), strands near (-120, +130).

**When to use it.** Validating an experimental or predicted model (outliers flag errors), checking the backbone
conformation of a site of interest, teaching secondary structure.

**How it works.** Dihedral from four atoms with the IUPAC sign convention (`atan2` form). Residues are counted in
broad boxes (alpha-R, beta/PPII, alpha-L, other). Residues next to a chain break (C-N > 2 Å) are skipped.

**Pitfalls.** The boxes are coarse; MolProbity uses residue-specific probability contours (Gly, Pro, pre-Pro
differ). A few genuine strained residues exist in good structures, usually at functional sites.

**On the demo data.** The bundle + hairpin built from known phi/psi (helices -57/-47; strands and a type I' turn
from a tuned set), so the measured angles are compared with the designed ones.""",
    input_kind="pdb", run=_run_rama, demo=_demo_rama, input_help=PDB_HELP,
    params=[Param("show", "Glycine", "choice", "all", "all = also plot Gly (grey, allowed almost anywhere); non-Gly = "
                  "hide glycine.", choices=["all", "non-Gly"])],
    references=["Ramachandran G.N., Ramakrishnan C., Sasisekharan V. (1963) Stereochemistry of polypeptide chain "
                "configurations. J Mol Biol 7:95-99.",
                "Lovell S.C. et al. (2003) Structure validation by C-alpha geometry: phi, psi and C-beta deviation. "
                "Proteins 50:437-450."],
    tags=["phi", "psi", "dihedral", "validation", "backbone", "MolProbity"]))
