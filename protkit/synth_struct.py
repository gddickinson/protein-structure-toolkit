"""Synthetic structures with known answers (all seeded and built from ideal geometry; see synth_build.py):

- `bundle()`         four-helix up-down bundle (one chain, unmodelled loops = numbering gaps); hydrophobic core
- `hairpin()`        beta-hairpin (two H-bonded antiparallel strands + a type I' turn)
- `demo_protein()`   bundle (A) + hairpin (B) + irregular coil (C) with the designed secondary structure, phi/psi
- `model_pair()`     "experimental" bundle and a "predicted model" (noise + one helix swung by a hinge + rigid move)
- `pore()`           tetrameric channel: four tilted pore-lining helices + four outer helices, a hydrophobic gate and a
                     polar ring with designed pore radii, charged rings at both mouths
- `pocket_cup()`     seven-helix barrel with a helical floor: a closed-bottom cavity of known position
- `af_model()`       AlphaFold-style model: two folded domains, a disordered linker and tail, pLDDT in the B-factor
                     column and a matching synthetic PAE matrix
"""
from __future__ import annotations

import numpy as np

from .synth_build import (apply, build_chain, ca_loop, facing, ideal_helix, rot_axis, set_sequence, to_structure)

CORE, BOUNDARY, SURFACE = "LIVLFAILVL", "AMTAV", "EKQRSEKDNKE"
HAIRPIN_PHI = [-72, -90, -84, -116, -104, -110, -125, 55, 90, -125, -104, -114, -91, -129, -68, -199]
HAIRPIN_PSI = [65, 111, 147, 105, 138, 125, 130, 40, 0, 100, 128, 109, 117, 89, 190, 97]


def _assign_by_facing(res, score, rng, core_cut=0.45, boundary_cut=-0.1):
    seq = "".join(rng.choice(list(CORE)) if s > core_cut else rng.choice(list(BOUNDARY)) if s > boundary_cut
                  else rng.choice(list(SURFACE)) for s in score)
    return set_sequence(res, seq), seq


def bundle(n_helices: int = 4, length: int = 18, radius: float = 7.2, loop_gap: int = 4, seed: int = 0):
    """Returns (residues with resseq, info). info: helix index per residue, core mask, designed SS ('H')."""
    rng = np.random.default_rng(seed)
    out, helix_id, core = [], [], []
    num = 1
    for h in range(n_helices):
        res = ideal_helix("A" * length)
        if h % 2:
            res = apply(res, rot_axis([1, 0, 0], 180))
        ang = 360.0 * h / n_helices
        R = rot_axis([0, 0, 1], ang)
        res = apply(res, R, R @ np.array([radius, 0.0, 0.0]))
        centre = R @ np.array([radius, 0.0, 0.0])
        score = facing(res, lambda ca, c=centre: np.array([c[0], c[1], ca[2]]), lambda ca: np.array([0, 0, ca[2]]))
        res, _ = _assign_by_facing(res, score, rng)
        for r, s in zip(res, score):
            r["resseq"] = num
            num += 1
            helix_id.append(h)
            core.append(s > 0.45)
            out.append(r)
        num += loop_gap
    return out, {"helix": np.array(helix_id), "core": np.array(core), "ss": "H" * len(out)}


def hairpin(seq: str = "KVTVEVTNGKYEVTVE"):
    res = build_chain(seq[:16].ljust(16, "V"), np.array(HAIRPIN_PHI, float), np.array(HAIRPIN_PSI, float))
    ss = "C" + "E" * 6 + "CC" + "E" * 6 + "C"
    return res, ss


def coil(n: int = 36, seed: int = 4):
    """Irregular chain: phi/psi drawn from alpha-R, beta, PPII and (for Gly) alpha-L basins with 12 deg scatter,
    never three alpha-R residues in a row (so it stays coil). Returns residues with their phi/psi."""
    rng = np.random.default_rng(seed)
    basins = {"a": (-63, -42), "b": (-120, 130), "p": (-70, 145), "l": (75, 20)}
    seq, phi, psi, last = "", [], [], ""
    for k in range(n):
        kind = rng.choice(list("abpl"), p=[0.3, 0.3, 0.28, 0.12])
        if kind == "a" and last.endswith("aa"):
            kind = "p"
        last += kind
        f, s_ = basins[kind]
        phi.append(f + rng.normal(0, 12))
        psi.append(s_ + rng.normal(0, 12))
        seq += "G" if kind == "l" else rng.choice(list("SPDNKETQAV"))
    return build_chain(seq, np.array(phi), np.array(psi))


def demo_protein(seed: int = 0):
    """Bundle (A) + hairpin (B) + irregular coil (C). Returns (Structure, truth) with truth: q3 string ('?' = not
    scored, chain C), phi, psi per residue (order of Structure.residues()), core mask (chain A), helix index."""
    a, info = bundle(seed=seed)
    b, ss_b = hairpin()
    b = apply(b, rot_axis([0, 1, 0], 90), np.array([22.0, 0.0, 0.0]))
    c = coil()
    cen = np.mean([r["atoms"]["CA"] for r in c], 0)
    c = apply(c, np.eye(3), np.array([0.0, 30.0, 0.0]) - cen)
    for ch in (b, c):
        for k, r in enumerate(ch):
            r["resseq"] = k + 1
    s = to_structure({"A": a, "B": b, "C": c}, "synthetic four-helix bundle + beta-hairpin + coil")
    phi = np.concatenate([[r["phi"] for r in x] for x in (a, b, c)])
    psi = np.concatenate([[r["psi"] for r in x] for x in (a, b, c)])
    q3 = info["ss"] + ss_b + "?" * len(c)
    return s, {"q3": q3, "phi": phi, "psi": psi, "core": info["core"], "helix": info["helix"]}


def model_pair(noise: float = 0.4, hinge_deg: float = 25.0, seed: int = 1):
    """(experimental, model, truth). The model = experimental + Gaussian noise (sd `noise` Å per coordinate) with the
    last helix rotated by `hinge_deg` about a hinge at its start, then rigidly rotated/translated."""
    rng = np.random.default_rng(seed)
    res, info = bundle(seed=0)
    exp = to_structure({"A": res}, "synthetic experimental structure")
    model = exp.copy()
    resseq = np.array([r["resseq"] for r in res])
    helix_of = dict(zip(resseq, info["helix"]))
    last = info["helix"].max()
    atom_moved = np.array([helix_of[n] == last for n in model.resseq])
    hinge = model.xyz[atom_moved].mean(0) + np.array([0, 0, 13.0 if last % 2 == 0 else -13.0])
    Rh = rot_axis([0, 1, 1], hinge_deg)
    model.xyz[atom_moved] = (model.xyz[atom_moved] - hinge) @ Rh.T + hinge
    model.xyz = model.xyz + rng.normal(0, noise, model.xyz.shape)
    Rg = rot_axis(rng.normal(size=3), 70.0)
    tg = np.array([15.0, -8.0, 4.0])
    model.xyz = model.xyz @ Rg.T + tg
    model.b = np.where(atom_moved, 65.0, 90.0)
    moved = np.array([helix_of[n] == last for n in resseq])
    return exp, model, {"moved_residues": moved, "R": Rg, "t": tg, "noise": noise, "hinge_deg": hinge_deg}


def pore(gate_tip_radius: float = 3.6, ring_tip_radius: float = 4.6, seed: int = 0):
    """Tetrameric channel along z. Returns (Structure, truth) with truth: gate (z, designed pore radius), polar ring
    (z, radius), charged rings (z, sign), axis."""
    rng = np.random.default_rng(seed)
    n_in, n_out = 26, 22
    inner = ideal_helix("A" * n_in)
    inner = apply(inner, rot_axis([0, 1, 0], 9.0), np.array([10.4, 0.0, 0.0]))  # cone: wider at the top
    sc = facing(inner, lambda ca: _helix_axis_point(inner, ca), lambda ca: np.array([0.0, 0.0, ca[2]]))
    z = np.array([r["atoms"]["CA"][2] for r in inner])
    pore_facing = sc > 0.75
    seq = ["L" if s > 0.3 else rng.choice(list("ASTGV")) if s > -0.3 else rng.choice(list("LIVFAM")) for s in sc]
    for i in np.nonzero(pore_facing)[0]:
        seq[i] = "A"
    cand = np.nonzero(pore_facing)[0]
    g = cand[np.argmin(np.abs(z[cand] + 9.0))]
    p = cand[np.argmin(np.abs(z[cand] - 7.0))]
    top = cand[np.argmax(z[cand])]
    bot = cand[np.argmin(z[cand])]
    seq[g], seq[p], seq[top], seq[bot] = "L", "T", "E", "K"
    inner = set_sequence(inner, "".join(seq))
    _pull_tip(inner[g], "CG", gate_tip_radius)
    _pull_tip(inner[p], "OG1", ring_tip_radius)
    outer = ideal_helix("".join(rng.choice(list("LIVFAGMW")) for _ in range(n_out)))
    outer = apply(outer, rot_axis([0, 1, 0], -12.0), np.array([17.5, 6.0, 0.0]))
    for n, r in enumerate(outer):
        r["resseq"] = n + 1
    for n, r in enumerate(inner):
        r["resseq"] = n + 31
    chains = {"ABCD"[k]: apply(outer + inner, rot_axis([0, 0, 1], 90.0 * k)) for k in range(4)}
    gate_z = [inner[g]["atoms"]["CG"][2]]
    ring_z = [inner[p]["atoms"]["OG1"][2]]
    charged = [(float(inner[top]["atoms"]["CG"][2]), -1), (float(inner[bot]["atoms"]["CG"][2]), +1)]
    idx = {"gate": int(g + 31), "ring": int(p + 31), "top": int(top + 31), "bottom": int(bot + 31)}
    s = to_structure(chains, "synthetic tetrameric channel (pore along z)")
    truth = {"gate_z": float(gate_z[0]), "gate_radius": gate_tip_radius - 1.7,
             "ring_z": float(ring_z[0]), "ring_radius": ring_tip_radius - 1.52, "charged_rings": charged,
             "axis": np.array([0.0, 0.0, 1.0]), "residues": idx}
    return s, truth


def _helix_axis_point(res, ca):
    """Closest point on the line through the first/last residue CA means (helix axis) to `ca`."""
    pts = np.array([r["atoms"]["CA"] for r in res])
    a, b = pts[:4].mean(0), pts[-4:].mean(0)
    u = (b - a) / np.linalg.norm(b - a)
    return a + ((ca - a) @ u) * u


def _pull_tip(r, name, radius):
    """Move the side-chain tip atom towards the z axis so it sits exactly `radius` Å from it (same height as CB)."""
    cb = r["atoms"]["CB"]
    direction = -np.array([cb[0], cb[1], 0.0])
    direction /= np.linalg.norm(direction)
    r["atoms"][name] = np.array([0.0, 0.0, cb[2]]) - direction * radius


def pocket_cup(n_wall: int = 7, radius: float = 10.5, length: int = 14, seed: int = 2):
    """Barrel of `n_wall` helices around z with three floor helices underneath: an open-top cavity.
    Returns (Structure, truth) with the cavity centre and a membership function radius / z range."""
    rng = np.random.default_rng(seed)
    res_all, num = [], 1
    for h in range(n_wall):
        res = ideal_helix("A" * length)
        if h % 2:
            res = apply(res, rot_axis([1, 0, 0], 180))
        R = rot_axis([0, 0, 1], 360.0 * h / n_wall)
        c = R @ np.array([radius, 0, 0])
        res = apply(res, R, c)
        sc = facing(res, lambda ca, c=c: np.array([c[0], c[1], ca[2]]), lambda ca: np.array([0, 0, ca[2]]))
        res, _ = _assign_by_facing(res, sc, rng, core_cut=0.3)
        for r in res:
            r["resseq"] = num
            num += 1
        num += 3
        res_all += res
    zbot = -length * 1.56 / 2 - 5.0
    for y in (-7.5, 0.0, 7.5):
        res = ideal_helix("A" * length)
        res = apply(res, rot_axis([0, 1, 0], 90), np.array([0.0, y, zbot]))
        sc = facing(res, lambda ca, y=y: np.array([ca[0], y, zbot]), lambda ca: np.array([ca[0], ca[1], 0.0]))
        res, _ = _assign_by_facing(res, sc, rng, core_cut=0.3)
        for r in res:
            r["resseq"] = num
            num += 1
        num += 3
        res_all += res
    s = to_structure({"A": res_all}, "synthetic helical cup with a cavity")
    half = length * 1.56 / 2
    return s, {"centre": np.array([0.0, 0.0, -2.0]), "radius": 6.0, "z_range": (zbot + 3.0, half)}


def af_model(seed: int = 3):
    """AlphaFold-like model with pLDDT in the B-factor column. Returns (Structure, PAE matrix, truth) with truth:
    per-residue domain label (0, 1 = folded domains, -1 = disordered) and the designed pLDDT."""
    rng = np.random.default_rng(seed)
    dom_a, _ = bundle(n_helices=3, length=16, radius=6.0, loop_gap=0, seed=seed)
    dom_b, _ = bundle(n_helices=2, length=16, radius=5.0, loop_gap=0, seed=seed + 1)
    dom_b = apply(dom_b, rot_axis([1, 1, 0], 40), np.array([34.0, 4.0, 0.0]))
    chain, label, plddt = [], [], []

    def add(res, lab, lo, hi):
        for r in res:
            chain.append(r)
            label.append(lab)
            plddt.append(float(np.clip(rng.normal((lo + hi) / 2, (hi - lo) / 4), lo, hi)))

    def ca_only(points):
        return [{"aa": rng.choice(list("SGEPKDNQ")), "atoms": {"CA": p}} for p in points]

    def helices(res, length):
        return [res[i:i + length] for i in range(0, len(res), length)]
    tail_n = ca_loop(dom_a[0]["atoms"]["CA"] + np.array([0, 0, -20.0]), dom_a[0]["atoms"]["CA"], 10,
                     np.array([-6.0, 3, 0]), rng, 1.0)
    add(ca_only(tail_n), -1, 25, 45)
    ha = helices(dom_a, 16)
    for k, h in enumerate(ha):
        add(h, 0, 85, 96)
        if k + 1 < len(ha):
            add(ca_only(ca_loop(h[-1]["atoms"]["CA"], ha[k + 1][0]["atoms"]["CA"], 3, np.array([0, 0, 3.0]))), 0, 70,
                82)
    link = ca_loop(ha[-1][-1]["atoms"]["CA"], dom_b[0]["atoms"]["CA"], 14, np.array([0, 12.0, 6]), rng, 1.5)
    add(ca_only(link), -1, 30, 50)
    hb = helices(dom_b, 16)
    add(hb[0], 1, 82, 94)
    add(ca_only(ca_loop(hb[0][-1]["atoms"]["CA"], hb[1][0]["atoms"]["CA"], 3, np.array([0, 0, 3.0]))), 1, 65, 80)
    add(hb[1], 1, 82, 94)
    tail_c = ca_loop(hb[1][-1]["atoms"]["CA"], hb[1][-1]["atoms"]["CA"] + np.array([12.0, -14, 8]), 12,
                     np.array([4.0, 0, 6]), rng, 1.2)
    add(ca_only(tail_c), -1, 20, 40)
    for k, (r, p) in enumerate(zip(chain, plddt)):
        r["resseq"], r["b"] = k + 1, round(p, 2)
    s = to_structure({"A": chain}, "synthetic AlphaFold-style model (pLDDT in B-factor)")
    lab = np.array(label)
    n = len(lab)
    same = (lab[:, None] == lab[None, :]) & (lab[:, None] >= 0)
    pae = np.where(same, rng.uniform(1.5, 5.0, (n, n)), rng.uniform(18.0, 28.0, (n, n)))
    pae[np.arange(n), np.arange(n)] = 0.25
    return s, pae, {"domain": lab, "plddt": np.array(plddt)}
