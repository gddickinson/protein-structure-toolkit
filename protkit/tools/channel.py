"""Ion-channel tools: pore radius profile (HOLE-like) and electrostatics along the pore."""
from __future__ import annotations

from functools import cache

import numpy as np

from .. import synth_struct
from ..core_helix import debye_length, dipole, potential, residue_charges
from ..core_pore import (HYDROPHOBIC, classify_radius, constrictions, lining_atoms, pore_profile, symmetry_axis,
                         vdw_radii)
from ..registry import Param, Tool, register
from ..results import Result
from .common import chain_colours, labels, series, structure, trace_image, unpack
from .structure import PDB_HELP

AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
HYDRATED = (("water (1.4 Å)", 1.4), ("hydrated K+ (3.31 Å)", 3.31), ("hydrated Ca2+ (4.12 Å)", 4.12))


@cache
def demo_pore():
    return synth_struct.pore()


def _demo_pore():
    s, t = demo_pore()
    return {"data": s, "truth": t}


def _run_pore(data, axis, step, max_radius, constriction_max):
    s, truth = unpack(data)
    s = structure(s)
    prot = s.select(s.is_protein)
    radii = vdw_radii(prot.element)
    u = None if axis == "auto" else np.array(AXES[axis], float)
    pr = pore_profile(prot.xyz, radii, u, None, step, max_radius)
    pos = pr["centres"] @ pr["axis"]
    r = pr["radius"]
    rl = prot.residues()
    owner = np.zeros(len(prot), int)
    for k, rr in enumerate(rl):
        owner[list(rr["atoms"].values())] = k
    lb = labels(rl)
    cons = constrictions(pos, r, constriction_max)
    res = Result(title="Pore radius profile")
    res.metric("Axis", " ".join(f"{v:+.2f}" for v in pr["axis"]), "", "Pore axis direction (auto = the symmetry axis "
               "of the oligomer, from the principal moments).")
    if np.isfinite(r).any():
        k = int(np.nanargmin(r))
        res.metric("Minimum radius", float(r[k]), "Å", "Radius of the largest sphere that passes the narrowest point.")
        res.metric("At position", float(pos[k]), "Å", "Coordinate along the axis of the narrowest point.")
        res.metric("Reading", classify_radius(float(r[k])), "", "Water radius 1.4 Å; partly dehydrated ions need ~2 Å, "
                   "fully hydrated K+ ~3.3 Å. Hydrophobic sites narrower than ~2.3 Å usually dewet and block ions "
                   "(Aryal et al. 2015).")
    if truth.get("gate_z") is not None:
        def near(z):
            m = [c for c in cons if abs(c[1] - z) < 3]
            return min(m, key=lambda c: abs(c[1] - z)) if m else None
        g, p = near(truth["gate_z"]), near(truth["ring_z"])
        res.metric("Gate radius error", abs(g[2] - truth["gate_radius"]) if g else None, "Å", "|measured - designed| "
                   f"radius at the hydrophobic gate (designed {truth['gate_radius']:.2f} Å).")
        res.metric("Gate position error", abs(g[1] - truth["gate_z"]) if g else None, "Å", "Distance along the axis "
                   "between the detected and designed gate.")
        res.metric("Polar ring radius error", abs(p[2] - truth["ring_radius"]) if p else None, "Å", "Second, wider "
                   f"constriction formed by a ring of Thr hydroxyls (designed {truth['ring_radius']:.2f} Å).")
    rows = []
    for i, z, rad in cons:
        at = lining_atoms(prot.xyz, radii, pr["centres"][i], rad)
        rr = sorted(set(owner[at].tolist()))
        hyd = np.mean([rl[j]["aa"] in HYDROPHOBIC for j in rr]) if rr else 0
        rows.append([round(z, 2), round(rad, 2), classify_radius(rad), round(float(hyd), 2),
                     " ".join(lb[j] for j in rr)])
    res.table("Constrictions", ["position (Å)", "radius (Å)", "reading", "hydrophobic fraction", "lining residues"],
              rows)
    lim = [p for p in (np.nanmin(pos), np.nanmax(pos))]
    ser = [series(pos, r, "pore radius", "line")]
    for (name, v), col in zip(HYDRATED, ("#ff8f6b", "var(--accent2)", "var(--accent3)")):
        ser.append(series(lim, [v, v], name, color=col, dash=True))
    if truth.get("gate_z") is not None:
        ser.append(series([truth["gate_z"], truth["ring_z"]], [truth["gate_radius"], truth["ring_radius"]],
                          "designed constrictions", "scatter", "#ff5c7a"))
    res.plot("Radius along the pore axis", ser, "position along axis (Å)", "radius (Å)",
             caption="NaN gaps = outside the protein (sphere wider than the probe limit).")
    ok = np.isfinite(r)
    cols = np.where(r[ok, None] < 1.15, [[255, 80, 80]], np.where(r[ok, None] < 2.3, [[61, 255, 143]], [[122, 168,
                                                                                                         255]]))
    spheres = [(c, rad, tuple(int(v) for v in col)) for c, rad, col in zip(pr["centres"][ok], r[ok], cols)][::2]
    CA = prot.atom_coords("CA", rl)
    front = (CA - pr["centre"]) @ np.cross(pr["axis"], [0.3, 0.9, 0.1])
    keep = front < 4 if len(s.chains()) > 1 else np.ones(len(rl), bool)
    CA2 = np.where(keep[:, None], CA, np.nan)
    res.image("Pore (side view)", trace_image(rl, CA2, chain_colours(rl), "red < 1.15 Å, green < 2.3 Å, blue wider",
                                              elev=0, azim=0, spheres=spheres),
              "Pore-lining spheres along the axis over the C-alpha trace (front residues hidden).")
    res.note("**Reading it.** A narrow hydrophobic constriction (green/red at Leu/Ile/Val/Phe rings) is the classic "
             "closed hydrophobic gate of K+, Na+, TRP and PIEZO-like channels; polar or carbonyl-lined narrow "
             "regions can be selectivity filters that conduct partly dehydrated ions. Radius alone does not prove "
             "conduction: simulations (e.g. CHAP) test pore hydration.")
    return res


register(Tool(
    id="pore_profile", title="Ion-channel pore radius profile (HOLE-like)", area="Ion channels", level="advanced",
    summary="Largest sphere that fits through the channel at each height: radius profile, constrictions, lining "
            "residues.",
    help="""**What it does.** Measures how wide the permeation pathway of a channel is all along its axis, finds the
constrictions (gates, selectivity filter) and lists the residues lining them.

**When to use it.** Deciding whether a channel structure is open or closed, comparing states (apo vs agonist, WT vs
mutant), locating the gate of IP3 receptors, PIEZO1, TRP or K+ channels, checking predicted models of pores.

**How it works.** The axis is the symmetry axis of the oligomer (the principal axis whose moment differs from the
other two) or a chosen x/y/z. For each plane perpendicular to the axis (every `step` Å) the centre c is moved within
the plane (Nelder-Mead from the axis and from the previous slice's centre) to maximise the clearance
`f(c) = min_i(|c - x_i| - r_vdw,i)`; the maximum is the pore radius at that height (Smart et al. 1996).
Constrictions are local minima below a threshold; lining atoms touch the sphere surface within 1 Å.

**Pitfalls.** The axis must actually run through the pore (orient the channel along z if auto fails, e.g. for
heteromers). Missing side chains make pores look wider; mobile side chains can open or close a hydrophobic gate.
Lateral fenestrations and side portals (as in PIEZO1 or IP3R) are not followed.

**On the demo data.** A synthetic tetrameric channel (pore along z): an inverted-teepee bundle of pore-lining
helices with a Leu ring placed to give a 1.90 Å hydrophobic gate and a Thr ring giving a 3.08 Å polar constriction,
both checked against the profile.""",
    input_kind="pdb", run=_run_pore, demo=_demo_pore, input_help=PDB_HELP + " Orient the pore along z for 'z' mode.",
    params=[Param("axis", "Pore axis", "choice", "auto", "auto = symmetry axis of the oligomer; x / y / z = use that "
                  "coordinate axis through the protein centre (e.g. OPM/PDBTM membrane-oriented files use z).",
                  choices=["auto", "x", "y", "z"]),
            Param("step", "Step", "float", 0.5, "Spacing between slices along the axis.", 0.1, 3.0, 0.1, unit="Å"),
            Param("max_radius", "Probe limit", "float", 10.0, "Slices where the sphere would exceed this are treated "
                  "as outside the protein.", 4, 30, 1, unit="Å"),
            Param("constriction_max", "Constriction threshold", "float", 3.5, "Local minima narrower than this are "
                  "reported as constrictions.", 0.5, 8, 0.1, unit="Å")],
    references=["Smart O.S., Neduvelil J.G., Wang X., Wallace B.A., Sansom M.S.P. (1996) HOLE: a program for the "
                "analysis of the pore dimensions of ion channel structural models. J Mol Graph 14:354-360.",
                "Aryal P., Sansom M.S.P., Tucker S.J. (2015) Hydrophobic gating in ion channels. J Mol Biol "
                "427:121-130.",
                "Nightingale E.R. (1959) Phenomenological theory of ion solvation. Effective radii of hydrated ions. "
                "J Phys Chem 63:1381-1387."],
    tags=["HOLE", "pore", "gate", "ion channel", "selectivity filter", "PIEZO1", "IP3 receptor"]))


def _run_elec(data, ph, ionic_strength, axis, slab):
    s, truth = unpack(data)
    s = structure(s)
    prot = s.select(s.is_protein)
    ch = residue_charges(prot, ph)
    if not ch:
        raise ValueError("no titratable groups found")
    q = np.array([c[1] for c in ch])
    xyz = np.array([c[2] for c in ch])
    u = symmetry_axis(prot.xyz) if axis == "auto" else np.array(AXES[axis], float)
    c0 = prot.xyz.mean(0)
    p_vec, p_d = dipole(q, xyz, c0)
    rl = prot.residues()
    lb = labels(rl)
    res = Result(title="Electrostatics (charges, dipole, potential on the axis)")
    res.metric("Net charge", float(q.sum()), "e", f"Sum of Henderson-Hasselbalch charges at pH {ph:g} (EMBOSS pKa).")
    res.metric("Charged groups", int((np.abs(q) > 0.5).sum()), "", "Mostly Asp, Glu, Lys, Arg and the termini.")
    res.metric("Dipole moment", p_d, "D", "About the protein's centre of geometry (depends on that choice when the "
               "net charge is not zero).")
    res.metric("Debye length", debye_length(ionic_strength), "Å", "Distance over which salt screens a charge.")
    s_ax = (prot.xyz - c0) @ u
    zs = np.arange(s_ax.min() - 5, s_ax.max() + 5, 0.5)
    phi = potential(c0 + zs[:, None] * u, q, xyz, ionic_strength)
    if truth.get("charged_rings"):
        for z, sign in truth["charged_rings"]:
            m = np.abs(zs - z) < 6
            k = np.argmin(phi[m]) if sign < 0 else np.argmax(phi[m])
            ok = np.sign(phi[m][k]) == sign
            res.metric(f"{'Acidic' if sign < 0 else 'Basic'} ring found", f"{'yes' if ok else 'no'} "
                       f"({abs(zs[m][k] - z):.1f} Å off)", "", "Potential extremum of the right sign within 6 Å of "
                       "the designed charged ring (Glu ring at the top, Lys ring at the bottom).")
    edges = np.arange(s_ax.min() - slab, s_ax.max() + slab, slab)
    qa = (xyz - c0) @ u
    hist = np.array([q[(qa >= a) & (qa < a + slab)].sum() for a in edges])
    res.plot("Potential on the axis", [series(zs, phi, "phi (kT/e)"), series([zs[0], zs[-1]], [0, 0], "",
                                                                         color="var(--mute)")],
             "position along axis (Å)", "kT/e", caption="Screened Coulomb potential at points on the axis in a "
             "uniform dielectric (water). Negative wells attract cations.")
    res.plot("Charge per slab", [series(edges + slab / 2, hist, f"net charge per {slab:g} Å slab", "bar")],
             "position along axis (Å)", "e")
    cols = np.full((len(rl), 3), (110, 120, 150), np.uint8)
    pts = [(xyz[q < -0.5], (255, 90, 90), 3.5), (xyz[q > 0.5], (90, 140, 255), 3.5)]
    res.image("Charges (side view)", trace_image(rl, prot.atom_coords("CA", rl), cols, "red acidic, blue basic",
                                                 elev=0, azim=0, points=pts), "")
    res.table("Charged groups", ["residue", "charge", "position on axis (Å)"],
              sorted([[lb[k], round(float(c), 2), round(float((x - c0) @ u), 1)] for k, c, x in ch if abs(c) > 0.05],
                     key=lambda r: r[2]))
    res.note("**Reading it.** Rings of acidic residues at a channel entrance concentrate cations (e.g. Ca2+-selective "
             "channels); basic rings repel them. This uniform-dielectric model ignores the low-dielectric protein "
             "interior and membrane, so magnitudes are rough: use APBS (Poisson-Boltzmann) for quantitative work.")
    return res


register(Tool(
    id="electrostatics", title="Charge distribution, dipole and pore potential", area="Ion channels", level="advanced",
    summary="Charged groups at a chosen pH, net charge, dipole, charge per slab and a screened potential along the "
            "pore axis.",
    help="""**What it does.** Assigns charges to titratable groups at a chosen pH, reports the net charge and dipole
moment, and shows how charge and electrostatic potential are distributed along an axis (the pore of a channel).

**When to use it.** Explaining ion selectivity (acidic rings at the mouth of cation channels), looking for
charged clusters in a binding site, comparing charge between orthologues or mutants, orienting a protein near a
membrane by its dipole.

**How it works.** Henderson-Hasselbalch fractions (EMBOSS pKa) placed on the charged atoms (carboxylate O, Lys NZ,
Arg guanidinium; else the outermost side-chain atom), plus the chain termini. Dipole `p = sum q_i (x_i - c)`
(1 e Å = 4.803 D). Potential at points on the axis: `phi = l_B sum q_i exp(-r_i / lambda_D) / r_i` (kT/e) with
Bjerrum length l_B = 7.1 Å and Debye length `lambda_D = 3.04 / sqrt(I) Å` (I in M).

**Pitfalls.** A uniform water dielectric ignores the protein and membrane (which strengthen interactions), and
fixed pKa values ignore shifts in buried sites. Use APBS or similar Poisson-Boltzmann solvers for quantitative
potentials; this tool is for a first, transparent look.

**On the demo data.** The synthetic tetrameric channel with a ring of four Glu at the top mouth and four Lys at the
bottom: the potential should be most negative near the top ring and most positive near the bottom one.""",
    input_kind="pdb", run=_run_elec, demo=_demo_pore, input_help=PDB_HELP,
    params=[Param("ph", "pH", "float", 7.0, "pH used for the charge of each titratable group.", 0, 14, 0.1),
            Param("ionic_strength", "Ionic strength", "float", 0.15, "Salt concentration that screens charges "
                  "(0.15 M = physiological).", 0.001, 2.0, 0.01, unit="M"),
            Param("axis", "Axis", "choice", "auto", "Axis for the profiles: auto = symmetry/long axis; or x / y / z.",
                  choices=["auto", "x", "y", "z"]),
            Param("slab", "Slab width", "float", 2.0, "Thickness of the slabs for the charge histogram.", 0.5, 10, 0.5,
                  unit="Å")],
    references=["Debye P., Hückel E. (1923) Zur Theorie der Elektrolyte. Physikalische Zeitschrift 24:185-206.",
                "Baker N.A. et al. (2001) Electrostatics of nanosystems: application to microtubules and the "
                "ribosome. PNAS 98:10037-10041.",
                "Doyle D.A. et al. (1998) The structure of the potassium channel: molecular basis of K+ conduction and "
                "selectivity. Science 280:69-77."],
    tags=["charge", "dipole", "Debye-Hückel", "electrostatics", "selectivity", "ion channel"]))
