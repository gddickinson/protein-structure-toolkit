"""Small, dependency-free reader/writer for macromolecular coordinates: PDB format (fixed columns) and a minimal
mmCIF `_atom_site` reader; AlphaFold PAE JSON. A `Structure` keeps per-atom numpy arrays; extra MODELs (NMR
ensembles, or a model + reference pair) are kept in `.models`.
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field

import numpy as np

from .seqdata import THREE

FIELDS = ("record", "name", "altloc", "resname", "chain", "resseq", "icode", "occ", "b", "element")


@dataclass
class Structure:
    record: np.ndarray
    name: np.ndarray
    altloc: np.ndarray
    resname: np.ndarray
    chain: np.ndarray
    resseq: np.ndarray
    icode: np.ndarray
    xyz: np.ndarray
    occ: np.ndarray
    b: np.ndarray
    element: np.ndarray
    title: str = ""
    models: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.name)

    def select(self, mask) -> Structure:
        m = np.asarray(mask)
        kw = {f: getattr(self, f)[m] for f in FIELDS}
        return Structure(xyz=self.xyz[m], title=self.title, **kw)

    def copy(self) -> Structure:
        return self.select(np.ones(len(self), bool))

    @property
    def is_protein(self) -> np.ndarray:
        return np.isin(self.resname, list(THREE)) & (self.record == "ATOM") | np.isin(self.resname, ["MSE"])

    def chains(self) -> list[str]:
        return list(dict.fromkeys(self.chain.tolist()))

    def residue_keys(self, protein_only: bool = True) -> list[tuple[str, int, str]]:
        m = self.is_protein if protein_only else np.ones(len(self), bool)
        keys = zip(self.chain[m].tolist(), self.resseq[m].tolist(), self.icode[m].tolist())
        return list(dict.fromkeys(keys))

    def residues(self, protein_only: bool = True) -> list[dict]:
        """Per residue: chain, resseq, icode, resname, one-letter code and {atom name: atom index}."""
        out, where = [], {}
        m = self.is_protein if protein_only else np.ones(len(self), bool)
        for i in np.nonzero(m)[0]:
            k = (self.chain[i], int(self.resseq[i]), self.icode[i])
            if k not in where:
                where[k] = len(out)
                out.append({"chain": k[0], "resseq": k[1], "icode": k[2], "resname": self.resname[i],
                            "aa": THREE.get(self.resname[i], "X"), "atoms": {}})
            out[where[k]]["atoms"].setdefault(self.name[i], int(i))
        return out

    def atom_coords(self, atom: str = "CA", residues: list[dict] | None = None) -> np.ndarray:
        """(n_res, 3) coordinates of `atom` per residue (NaN where missing)."""
        res = residues if residues is not None else self.residues()
        out = np.full((len(res), 3), np.nan)
        for k, r in enumerate(res):
            if atom in r["atoms"]:
                out[k] = self.xyz[r["atoms"][atom]]
        return out

    def sequence(self, chain: str | None = None) -> str:
        return "".join(r["aa"] for r in self.residues() if chain is None or r["chain"] == chain)


def _element(name: str, given: str) -> str:
    g = given.strip().upper()
    if g:
        return g
    n = name.strip().upper()
    return (n.lstrip("0123456789")[:1] or "C") if n[:2] not in ("FE", "ZN", "MG", "CA", "CL", "NA") else n[:2]


def _build(rows: list[tuple], title: str = "") -> Structure:
    if not rows:
        return empty()
    cols = list(zip(*rows))
    return Structure(record=np.array(cols[0]), name=np.array(cols[1]), altloc=np.array(cols[2]),
                     resname=np.array(cols[3]), chain=np.array(cols[4]), resseq=np.array(cols[5], int),
                     icode=np.array(cols[6]), xyz=np.array(cols[7], float).reshape(-1, 3),
                     occ=np.array(cols[8], float), b=np.array(cols[9], float), element=np.array(cols[10]), title=title)


def empty() -> Structure:
    e = np.array([], dtype=str)
    return Structure(record=e, name=e, altloc=e, resname=e, chain=e, resseq=np.array([], int), icode=e,
                     xyz=np.zeros((0, 3)), occ=np.array([]), b=np.array([]), element=e)


def _keep_altloc(rows: list[tuple]) -> list[tuple]:
    """Keep one conformer per atom: blank altloc, otherwise the first one seen (usually 'A')."""
    seen, out = {}, []
    for r in rows:
        key = (r[4], r[5], r[6], r[1])
        if key in seen:
            continue
        seen[key] = True
        out.append(r)
    return out


def parse_pdb(text: str) -> Structure:
    """Read ATOM/HETATM records (all MODELs; the first becomes the structure, the rest go to `.models`)."""
    models, rows, title = [], [], ""
    for line in text.splitlines():
        rec = line[:6].strip()
        if rec == "TITLE" and not title:
            title = line[10:].strip()
        elif rec == "ENDMDL":
            if rows:
                models.append(_keep_altloc(rows))
            rows = []
        elif rec in ("ATOM", "HETATM") and len(line) >= 54:
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                resseq = int(line[22:26])
            except ValueError as e:
                raise ValueError(f"bad coordinate line: {line[:60]!r}") from e
            occ = float(line[54:60]) if line[54:60].strip() else 1.0
            b = float(line[60:66]) if line[60:66].strip() else 0.0
            name = line[12:16].strip()
            rows.append((rec, name, line[16].strip(), line[17:20].strip(), line[21].strip() or "A", resseq,
                         line[26].strip(), xyz, occ, b, _element(name, line[76:78] if len(line) >= 78 else "")))
    if rows:
        models.append(_keep_altloc(rows))
    if not models:
        raise ValueError("no ATOM/HETATM records found: is this a PDB file?")
    s = _build(models[0], title)
    s.models = [_build(m, title) for m in models[1:]]
    return s


def parse_mmcif(text: str) -> Structure:
    """Minimal mmCIF reader: the `_atom_site` loop only (author chain / residue numbering), first model kept."""
    lines = text.splitlines()
    names, data, i = [], [], 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith("_atom_site."):
            i += 1
            while i < len(lines) and lines[i].startswith("_atom_site."):
                names.append(lines[i].strip().split(".", 1)[1])
                i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("loop_", "_", "#")):
                data.append(shlex.split(lines[i]))
                i += 1
            break
        i += 1
    if not names:
        raise ValueError("no _atom_site loop found: is this an mmCIF file?")
    col = {n: k for k, n in enumerate(names)}

    def g(row, *keys, default=""):
        for k in keys:
            if k in col and row[col[k]] not in ("?", "."):
                return row[col[k]]
        return default
    rows, model0 = [], None
    for r in data:
        if len(r) != len(names):
            continue
        mdl = g(r, "pdbx_PDB_model_num", default="1")
        model0 = model0 or mdl
        if mdl != model0:
            continue
        name = g(r, "auth_atom_id", "label_atom_id")
        rows.append((g(r, "group_PDB", default="ATOM"), name, g(r, "label_alt_id"),
                     g(r, "auth_comp_id", "label_comp_id"), g(r, "auth_asym_id", "label_asym_id", default="A"),
                     int(float(g(r, "auth_seq_id", "label_seq_id", default="0"))), g(r, "pdbx_PDB_ins_code"),
                     (float(g(r, "Cartn_x")), float(g(r, "Cartn_y")), float(g(r, "Cartn_z"))),
                     float(g(r, "occupancy", default="1")), float(g(r, "B_iso_or_equiv", default="0")),
                     _element(name, g(r, "type_symbol"))))
    return _build(_keep_altloc(rows))


def read_structure(text: str, name: str = "") -> Structure:
    if name.lower().endswith((".cif", ".mmcif")) or ("_atom_site." in text and "ATOM  " not in text[:5000]):
        return parse_mmcif(text)
    return parse_pdb(text)


def write_pdb(s: Structure, title: str = "", models: list[Structure] | None = None) -> str:
    """PDB text (one MODEL per structure when `models` is given, the structure itself first)."""
    def block(st: Structure) -> list[str]:
        out = []
        for i in range(len(st)):
            nm = st.name[i]
            nm = f" {nm:<3}" if len(nm) < 4 and len(st.element[i]) == 1 else f"{nm:<4}"
            x, y, z = st.xyz[i]
            out.append(f"{st.record[i]:<6}{(i + 1) % 100000:>5} {nm}{st.altloc[i]:1}{st.resname[i]:>3} "
                       f"{st.chain[i]:1}{st.resseq[i]:>4}{st.icode[i]:1}   {x:8.3f}{y:8.3f}{z:8.3f}"
                       f"{st.occ[i]:6.2f}{st.b[i]:6.2f}          {st.element[i]:>2}")
        return out
    lines = [f"TITLE     {title or s.title}"[:80]] if (title or s.title) else []
    if models:
        for k, st in enumerate([s] + list(models), 1):
            lines += [f"MODEL     {k:>4}"] + block(st) + ["ENDMDL"]
    else:
        lines += block(s)
    return "\n".join(lines + ["END"]) + "\n"


def load_pae(raw: bytes | str) -> np.ndarray:
    """Predicted aligned error matrix from AlphaFold JSON (AFDB v3+ list format, ColabFold dict, or the old
    residue1/residue2/distance format)."""
    obj = json.loads(raw)
    if isinstance(obj, list):
        obj = obj[0]
    for key in ("predicted_aligned_error", "pae"):
        if key in obj:
            return np.array(obj[key], float)
    if "distance" in obj and "residue1" in obj:
        n = int(max(obj["residue1"]))
        m = np.zeros((n, n))
        m[np.array(obj["residue1"]) - 1, np.array(obj["residue2"]) - 1] = obj["distance"]
        return m
    raise ValueError("no PAE matrix found in this JSON")
