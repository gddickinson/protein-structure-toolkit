"""Model tools: AlphaFold confidence (pLDDT, PAE domains) and grid-based pocket detection."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from .. import draw, synth_struct
from ..core_pore import HYDROPHOBIC, find_pockets, pocket_lining, vdw_radii
from ..core_seq import residue_f1, segments
from ..pdbio import load_pae
from ..registry import Param, Tool, register
from ..results import Result
from .common import labels, series, structure, trace_image, unpack
from .structure import PDB_HELP


def pae_domains(pae: np.ndarray, plddt: np.ndarray, cutoff: float = 10.0, min_size: int = 10,
                min_plddt: float = 50.0) -> np.ndarray:
    """Domain label per residue from the PAE matrix: average-linkage clustering of the symmetrised PAE among
    residues with pLDDT >= min_plddt, cut at `cutoff` Å; clusters smaller than min_size and low-pLDDT residues get
    -1."""
    n = len(pae)
    lab = np.full(n, -1)
    ok = np.nonzero(plddt >= min_plddt)[0]
    if len(ok) < 2:
        return lab
    D = (pae + pae.T)[np.ix_(ok, ok)] / 2
    np.fill_diagonal(D, 0)
    cl = fcluster(linkage(squareform(D, checks=False), "average"), cutoff, "distance")
    k = 0
    for c in np.unique(cl):
        members = ok[cl == c]
        if len(members) >= min_size:
            lab[members] = k
            k += 1
    return lab


def _demo_af():
    s, pae, truth = synth_struct.af_model()
    return {"data": s, "truth": truth, "pae": pae}


def _run_af(data, low_cutoff, pae_path, pae_cutoff):
    pae = data.get("pae") if isinstance(data, dict) else None
    s, truth = unpack(data)
    s = structure(s)
    rl = s.residues()
    if not rl:
        raise ValueError("no protein residues found")
    CA = s.atom_coords("CA", rl)
    plddt = np.array([s.b[r["atoms"].get("CA", next(iter(r["atoms"].values())))] for r in rl])
    if pae_path.strip():
        p = Path(pae_path.strip()).expanduser()
        if not p.is_file():
            raise ValueError(f"PAE file not found: {p}")
        pae = load_pae(p.read_bytes())
    res = Result(title="AlphaFold confidence")
    if plddt.max() > 100 or plddt.min() < 0:
        res.note("**Warning:** B-factors outside 0-100: this does not look like an AlphaFold model (pLDDT is stored "
                 "in the B-factor column). The numbers below treat B-factors as pLDDT anyway.")
    n = len(plddt)
    res.metric("Mean pLDDT", float(plddt.mean()), "", "Average per-residue confidence (0-100).")
    for lo, hi, name in ((90, 101, "Very high (> 90)"), (70, 90, "Confident (70-90)"), (50, 70, "Low (50-70)"),
                         (-1, 50, "Very low (< 50)")):
        res.metric(name, 100 * ((plddt >= lo) & (plddt < hi)).mean(), "%", "Share of residues in this AlphaFold "
                   "confidence band (Tunyasuvunakool et al. 2021).")
    low = segments(plddt < low_cutoff, 5)
    if truth.get("domain") is not None:
        res.metric("Low-confidence F1 vs disordered", residue_f1(plddt < low_cutoff, truth["domain"] < 0), "",
                   "Agreement between residues below the cutoff and the residues built as disordered in the demo.")
    lab = None
    if pae is not None:
        pae = np.asarray(pae, float)
        if pae.shape != (n, n):
            raise ValueError(f"PAE matrix is {pae.shape}, structure has {n} residues")
        lab = pae_domains(pae, plddt, pae_cutoff)
        res.metric("Domains from PAE", int(lab.max() + 1), "", f"Groups of confident residues with mutual PAE below "
                   f"~{pae_cutoff:g} Å (average linkage). Their relative placement is trustworthy within a group, "
                   "not between groups.")
        if truth.get("domain") is not None:
            m = truth["domain"] >= 0
            res.metric("Domain ARI", adjusted_rand_score(truth["domain"][m], lab[m]), "", "Agreement of PAE domains "
                       "with the designed folded domains (adjusted Rand index; 1 = identical).")
        ovl = []
        for k in range(int(lab.max()) + 1):
            idx = np.nonzero(lab == k)[0]
            ovl.append({"x": [int(idx[0]), int(idx[-1])], "y": [int(idx[0]), int(idx[-1])], "color": "#3dff8f", "r": 3})
        res.image("Predicted aligned error (PAE)", pae, "Expected position error (Å) of residue x when the model is "
                  "aligned on residue y. Dark blocks on the diagonal = confidently placed domains; circles mark each "
                  "domain's first and last residue.", cmap="viridis", vmin=0, vmax=30, overlay=ovl)
    cols = np.array([draw.plddt_colour(v) for v in plddt], np.uint8)
    res.image("Model coloured by pLDDT", trace_image(rl, CA, cols, "AlphaFold colours: blue > 90, cyan 70-90, "
                                                     "yellow 50-70, orange < 50"),
              "Low-confidence regions are often disordered in reality, or need a partner/ligand to fold.")
    x = np.arange(1, n + 1)
    ser = [series(x, plddt, "pLDDT"), series([1, n], [low_cutoff, low_cutoff], "cutoff", color="var(--warn)",
                                             dash=True)]
    if lab is not None:
        ser.append(series(x, np.where(lab >= 0, 10 + 5 * lab, np.nan), "PAE domain (step)", "step", "var(--accent3)"))
    res.plot("pLDDT per residue", ser, "residue", "pLDDT")
    lb = labels(rl)
    res.table("Low-confidence regions", ["from", "to", "length", "mean pLDDT"],
              [[lb[a], lb[b - 1], b - a, round(float(plddt[a:b].mean()), 1)] for a, b in low])
    res.note("**Reading it.** pLDDT > 70: backbone usually right; > 90: side chains too. < 50: treat as disordered, "
             "do not interpret its coordinates. A confident domain pair with high mutual PAE has an unknown relative "
             "orientation: do not measure distances between them.")
    return res


register(Tool(
    id="alphafold_confidence", title="AlphaFold confidence (pLDDT, PAE domains)", area="Models & pockets",
    level="advanced",
    summary="Per-residue pLDDT from the B-factor column, low-confidence regions, and domains from the PAE matrix.",
    help="""**What it does.** Reads the confidence AlphaFold stores in a model: per-residue pLDDT (in the B-factor
column) and, if supplied, the predicted aligned error (PAE) matrix. Reports confidence bands, low-confidence
stretches, and splits the model into confidently packed domains.

**When to use it.** Before using any predicted structure: deciding which parts to trust, where to cut constructs,
whether two domains' relative orientation is meaningful (e.g. the cytoplasmic and transmembrane parts of a
channel).

**How it works.** pLDDT bands follow the AlphaFold DB (> 90 very high, 70-90 confident, 50-70 low, < 50 very low).
Domains: residues with pLDDT >= 50 are clustered by average linkage on the symmetrised PAE, cut at the chosen
distance; clusters smaller than 10 residues are dropped. The PAE matrix is read from AlphaFold DB or ColabFold JSON
(local app / CLI: give its path; in Python pass `{"data": structure, "pae": matrix}`).

**Pitfalls.** pLDDT is a local measure: a confident domain can be wrongly placed relative to another (check PAE).
Low pLDDT may mean disorder or just a lack of evolutionary information. Not every B-factor column is pLDDT
(experimental structures and other predictors differ).

**On the demo data.** A synthetic model with two folded helical domains (high pLDDT), a disordered linker and two
disordered termini (low pLDDT), and a synthetic PAE matrix with low error inside each domain and high between.""",
    input_kind="pdb", run=_run_af, demo=_demo_af,
    input_help="An AlphaFold / ColabFold model (PDB or mmCIF) with pLDDT in the B-factor column.",
    params=[Param("low_cutoff", "Low-confidence cutoff", "float", 50.0, "Residues below this pLDDT are listed as "
                  "low-confidence regions (50 = AlphaFold's 'very low').", 0, 100, 5),
            Param("pae_path", "PAE JSON path (optional)", "str", "", "Path on this computer to the model's PAE JSON "
                  "(AlphaFold DB *_predicted_aligned_error_v4.json or ColabFold *_scores.json). Local app / CLI only."),
            Param("pae_cutoff", "Domain PAE cutoff", "float", 10.0, "Average-linkage distance (Å of PAE) at which "
                  "clusters are cut into domains: smaller = more, tighter domains.", 2, 30, 0.5, unit="Å")],
    references=["Jumper J. et al. (2021) Highly accurate protein structure prediction with AlphaFold. Nature "
                "596:583-589.",
                "Tunyasuvunakool K. et al. (2021) Highly accurate protein structure prediction for the human proteome. "
                "Nature 596:590-596.",
                "Mariani V. et al. (2013) lDDT: a local superposition-free score for comparing protein structures and "
                "models using distance difference tests. Bioinformatics 29:2722-2728."],
    tags=["AlphaFold", "pLDDT", "PAE", "model confidence", "domains", "ColabFold"]))


def _demo_pockets():
    s, t = synth_struct.pocket_cup()
    return {"data": s, "truth": t}


def _run_pockets(data, spacing, probe, min_buried, search):
    s, truth = unpack(data)
    s = structure(s)
    prot = s.select(s.is_protein)
    radii = vdw_radii(prot.element)
    pockets, info = find_pockets(prot.xyz, radii, spacing, probe, search, min_buried)
    rl = prot.residues()
    owner = np.zeros(len(prot), int)
    for k, r in enumerate(rl):
        owner[list(r["atoms"].values())] = k
    lb = labels(rl)
    res = Result(title="Pocket detection (grid buriedness)")
    res.metric("Pockets", len(pockets), "", "Connected groups of buried empty grid points (>= 15 points).")
    rows = []
    for k, p in enumerate(pockets[:10]):
        at = pocket_lining(p["points"], prot.xyz, radii)
        rr = sorted(set(owner[at].tolist()))
        hyd = np.mean([rl[i]["aa"] in HYDROPHOBIC for i in rr]) if rr else 0
        rows.append([k + 1, round(p["volume"], 0), round(p["buriedness"], 1), *np.round(p["centre"], 1).tolist(),
                     round(float(hyd), 2), " ".join(lb[i] for i in rr[:30])])
    if pockets:
        top = pockets[0]
        res.metric("Top pocket volume", top["volume"], "Å³", "Grid points x spacing^3 (a rough volume; drug-like "
                   "pockets are typically 300-1000 Å³).")
        res.metric("Top pocket buriedness", top["buriedness"], "of 13", "Mean number of the 13 lines through a point "
                   "that hit protein on both sides within the search distance.")
    if truth.get("centre") is not None and pockets:
        c, rad, (z0, z1) = truth["centre"], truth["radius"], truth["z_range"]
        g = info["grid"]
        inside = (np.hypot(g[..., 0] - c[0], g[..., 1] - c[1]) < rad) & (g[..., 2] > z0) & (g[..., 2] < z1)
        cav = inside & info["free"]
        P = pockets[0]["points"]
        pin = (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < rad) & (P[:, 2] > z0) & (P[:, 2] < z1)
        res.metric("Centre error", float(np.linalg.norm(pockets[0]["centre"] - c)), "Å", "Distance from the top "
                   "pocket's centre to the designed cavity centre.")
        res.metric("Precision (inside cavity)", float(pin.mean()), "", "Fraction of the top pocket's points inside "
                   "the designed cavity cylinder.")
        res.metric("Recall (cavity covered)", float(pin.sum() / max(cav.sum(), 1)), "", "Fraction of the cavity's "
                   "empty grid points included in the top pocket.")
    pal = [(61, 255, 143), (255, 207, 61), (255, 125, 160), (122, 168, 255), (255, 143, 107)]
    CA = prot.atom_coords("CA", rl)
    pts = [(p["points"][:: max(1, len(p["points"]) // 400)], pal[k % len(pal)], 2.2) for k, p in enumerate(pockets[:5])]
    grey = np.tile(np.array([[120, 130, 160]], np.uint8), (len(rl), 1))
    res.image("Pockets (side view)", trace_image(rl, CA, grey, "pocket 1 green, 2 yellow, 3 pink...", elev=10,
                                                 azim=20, points=pts), "C-alpha trace with pocket grid points.")
    res.image("Pockets (top view)", trace_image(rl, CA, grey, "looking down z", elev=90, azim=0, points=pts), "")
    b = info["buried"].astype(float)
    zc = int(np.argmax([(b[:, :, k] >= min_buried).sum() for k in range(b.shape[2])]))
    res.image(f"Buriedness slice (grid layer {zc})", np.where(info["free"][:, :, zc], b[:, :, zc], -1).T[::-1],
              "Empty grid points coloured by buriedness (0-13); protein atoms and their probe shell are black.",
              cmap="magma", vmin=-1, vmax=13)
    res.table("Pockets", ["#", "volume (Å³)", "buriedness", "x", "y", "z", "hydrophobic lining", "lining residues"],
              rows)
    res.note("**Reading it.** Large, buried, partly hydrophobic pockets are candidate ligand-binding sites. Confirm "
             "with "
             "conservation (functional pockets are conserved) and, for drug discovery, with docking or fragment "
             "screens. Shallow grooves score low on buriedness.")
    return res


register(Tool(
    id="pockets", title="Pocket detection (grid buriedness)", area="Models & pockets", level="advanced",
    summary="Find cavities and clefts as buried empty grid points (LIGSITE-like), rank by volume, list lining "
            "residues.",
    help="""**What it does.** Finds concave, enclosed empty spaces on a protein (pockets and cavities) where a ligand
could bind, and lists their size, buriedness and lining residues.

**When to use it.** Looking for drug-binding sites on a target (including predicted models), locating lipid or
ligand sites in channels, comparing pockets between conformations.

**How it works.** A grid (spacing ~1 Å) covers the protein. A point is empty if it is further than r_vdw + probe
from every atom centre. For each empty point, 13 lines (the 26 neighbour directions in opposite pairs) are followed
up to the search distance; a line counts if it hits protein in both directions (a protein-solvent-protein event,
LIGSITE, Hendlich et al. 1997). Points with buriedness >= threshold are joined into connected pockets (26-neighbour)
and ranked by volume. The idea is close to the buriedness step of fpocket (Le Guilloux et al. 2009), which uses
alpha spheres instead of a grid.

**Pitfalls.** Grid results depend on spacing and orientation (~1 Å effects). Very open sites (protein-protein
interfaces, shallow grooves) are missed; tunnels through a protein look like pockets. Pocket = geometry, not
druggability.

**On the demo data.** A synthetic seven-helix barrel with a three-helix floor: an open-topped cavity of known
position, plus grooves between helices that should rank lower.""",
    input_kind="pdb", run=_run_pockets, demo=_demo_pockets, input_help=PDB_HELP + " Protein atoms only are used.",
    params=[Param("spacing", "Grid spacing", "float", 1.0, "Distance between grid points; smaller = finer but slower "
                  "(cost grows with 1/spacing^3).", 0.5, 2.0, 0.1, unit="Å"),
            Param("probe", "Probe clearance", "float", 1.4, "Empty points must be this much further than the vdW "
                  "radius from every atom (1.4 Å = water).", 0.5, 3.0, 0.1, unit="Å"),
            Param("min_buried", "Buriedness threshold", "int", 9, "Minimum number of the 13 lines enclosed by protein "
                  "on both sides (higher = only deep pockets).", 4, 13, 1),
            Param("search", "Search distance", "float", 10.0, "How far each line is followed looking for protein.", 4,
                  20, 1, unit="Å")],
    references=["Hendlich M., Rippmann F., Barnickel G. (1997) LIGSITE: automatic and efficient detection of potential "
                "small molecule-binding sites in proteins. J Mol Graph Model 15:359-363.",
                "Le Guilloux V., Schmidtke P., Tuffery P. (2009) Fpocket: an open source platform for ligand pocket "
                "detection. BMC Bioinformatics 10:168."],
    tags=["pocket", "cavity", "druggability", "binding site", "LIGSITE", "fpocket"]))
