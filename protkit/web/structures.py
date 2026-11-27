"""Payload for the 3-D viewer page: C-alpha traces of the demo structures (with pLDDT, chain, pore spheres and
pocket points), small enough to ship as one JSON file on the static site."""
from __future__ import annotations

from functools import cache

import numpy as np

from .. import synth_struct
from ..core_geom import chain_breaks
from ..core_pore import find_pockets, pore_profile, vdw_radii


def _trace(s):
    res = s.residues()
    CA = s.atom_coords("CA", res)
    gaps = {a for a, _ in chain_breaks(res, CA)}
    out = []
    for ch in s.chains():
        idx = [k for k, r in enumerate(res) if r["chain"] == ch]
        segs, cur = [], []
        for k in idx:
            if np.isfinite(CA[k]).all():
                cur.append(k)
            if k in gaps and cur:
                segs.append(cur)
                cur = []
        if cur:
            segs.append(cur)
        out.append({"id": ch, "segments": [{"ca": np.round(CA[seg], 2).tolist(),
                                            "b": [round(float(s.b[res[k]["atoms"]["CA"]]), 1) for k in seg],
                                            "aa": "".join(res[k]["aa"] for k in seg)} for seg in segs]})
    return out


@cache
def structures() -> list[dict]:
    demo, _ = synth_struct.demo_protein()
    pore, t = synth_struct.pore()
    pr = pore_profile(pore.xyz, vdw_radii(pore.element), np.array([0, 0, 1.0]), step=1.0)
    ok = np.isfinite(pr["radius"])
    af, _, _ = synth_struct.af_model()
    cup, _ = synth_struct.pocket_cup()
    pk, _ = find_pockets(cup.xyz, vdw_radii(cup.element))
    pts = pk[0]["points"][::3].round(1).tolist() if pk else []
    return [
        {"id": "bundle", "title": "Four-helix bundle + beta-hairpin", "colour": "chain", "chains": _trace(demo),
         "note": "Up-down helical bundle (chain A, unmodelled loops shown as gaps) and a two-stranded hairpin (B)."},
        {"id": "channel", "title": "Tetrameric channel with pore spheres", "colour": "chain", "chains": _trace(pore),
         "spheres": [[*np.round(c, 2).tolist(), round(float(r), 2)] for c, r in zip(pr["centres"][ok],
                                                                                    pr["radius"][ok])],
         "note": "Four subunits around a central pore; spheres = pore radius profile (red narrow, green, blue wide). "
                 f"Designed hydrophobic gate {t['gate_radius']:.2f} Å."},
        {"id": "alphafold", "title": "AlphaFold-style model (pLDDT)", "colour": "plddt", "chains": _trace(af),
         "note": "Two confident domains (blue) joined by a disordered linker and tails (orange): low pLDDT."},
        {"id": "pocket", "title": "Helical cup with a pocket", "colour": "rainbow", "chains": _trace(cup),
         "points": pts, "note": "Seven-helix barrel with a floor; green points = the detected pocket."},
    ]
