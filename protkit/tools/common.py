"""Helpers shared by the tool modules: unpacking demo vs uploaded input, residue tables, structure pictures."""
from __future__ import annotations

import numpy as np

from .. import draw
from ..core_geom import chain_breaks
from ..pdbio import Structure


def unpack(data) -> tuple[object, dict]:
    """Demo inputs are dicts {"data": ..., "truth": {...}}; uploads are the loaded object itself."""
    if isinstance(data, dict) and "data" in data:
        return data["data"], data.get("truth", {})
    return data, {}


def records(data) -> list[tuple[str, str]]:
    if isinstance(data, str):
        from ..core_seq import parse_fasta
        return parse_fasta(data)
    return list(data)


def structure(data) -> Structure:
    if isinstance(data, str):
        from ..pdbio import read_structure
        return read_structure(data)
    if not isinstance(data, Structure):
        raise ValueError("this tool needs a structure (PDB or mmCIF file)")
    return data


def backbone(s: Structure):
    """(residues, N, CA, C, O, CB-or-CA) for protein residues."""
    res = s.residues()
    if not res:
        raise ValueError("no protein residues (ATOM records with standard amino-acid names) found")
    N, CA, C, O = (s.atom_coords(a, res) for a in ("N", "CA", "C", "O"))
    CB = s.atom_coords("CB", res)
    CB = np.where(np.isnan(CB), CA, CB)
    return res, N, CA, C, O, CB


def labels(res: list[dict]) -> list[str]:
    return [f"{r['chain']}:{r['aa']}{r['resseq']}{r['icode']}" for r in res]


def trace_image(res, CA, colours, title="", elev=15.0, azim=30.0, spheres=(), points=(), size=440):
    ch = [r["chain"] for r in res]
    gaps = chain_breaks(res, CA)
    ok = np.isfinite(CA).all(1)
    return draw.scene([(draw.trace_segments(np.where(ok[:, None], CA, np.nan), ch, gaps),
                        draw.expand_colours(np.asarray(colours, np.uint8), ch, gaps))],
                      spheres=spheres, points=points, elev=elev, azim=azim, title=title, size=size)


def chain_colours(res) -> np.ndarray:
    pal = np.array([(122, 168, 255), (255, 207, 61), (61, 255, 143), (255, 125, 160), (198, 212, 238),
                    (255, 143, 107)], np.uint8)
    ids = {c: k for k, c in enumerate(dict.fromkeys(r["chain"] for r in res))}
    return pal[[ids[r["chain"]] % len(pal) for r in res]]


def segments_table(segs, seq: str, kind: str):
    return [[kind, s + 1, e, e - s, seq[s:e]] for s, e in segs]


def series(x, y, name="", kind="line", color=None, **kw):
    d = {"name": name, "x": list(map(float, x)), "y": [None if not np.isfinite(v) else float(v) for v in y],
         "kind": kind}
    if color:
        d["color"] = color
    d.update(kw)
    return d


def band(segs, n, height, name, color):
    """A step series that is `height` inside the segments and 0 outside (shows designed or predicted regions)."""
    m = np.zeros(n)
    for s, e in segs:
        m[s:e] = height
    return series(np.arange(1, n + 1), m, name, "step", color)
