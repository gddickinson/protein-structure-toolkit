"""Building blocks for synthetic protein coordinates: NeRF chain growth from (phi, psi, omega), ideal helices with a
known screw axis, rigid placement, residue -> Structure conversion.

Atoms built per residue: N, CA, C, O, CB (not Gly; ideal L-geometry) and one gamma atom (CG / OG / SG / OG1 / CG1
depending on the residue; none for Gly and Ala). This "backbone + CB + gamma" model is a simplification of full side
chains, documented wherever a tool's demo depends on it.
"""
from __future__ import annotations

import numpy as np

from .pdbio import Structure, _build
from .seqdata import ONE_TO_THREE

GAMMA = {"S": "OG", "C": "SG", "T": "OG1", "V": "CG1", "I": "CG1"}
GAMMA_ELEMENT = {"OG": "O", "SG": "S", "OG1": "O", "CG1": "C", "CG": "C", "CD1": "C"}


def place(a, b, c, bond: float, angle: float, torsion: float) -> np.ndarray:
    """Natural extension reference frame: atom d with |cd| = bond, angle(b, c, d) = angle, dihedral(a,b,c,d) =
    torsion (degrees)."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    ang, tor = np.radians(angle), np.radians(torsion)
    d2 = np.array([-bond * np.cos(ang), bond * np.sin(ang) * np.cos(tor), bond * np.sin(ang) * np.sin(tor)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def ideal_cb(N, CA, C) -> np.ndarray:
    """Ideal C-beta position for an L-amino acid from backbone N, CA, C."""
    b, c = CA - N, C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def build_chain(seq: str, phi, psi, omega=None) -> list[dict]:
    """Residues [{aa, atoms: {name: xyz}, phi, psi}] grown by NeRF with standard bond lengths and angles."""
    n = len(seq)
    phi, psi = np.broadcast_to(phi, (n,)).astype(float), np.broadcast_to(psi, (n,)).astype(float)
    omega = np.full(n, 180.0) if omega is None else np.broadcast_to(omega, (n,)).astype(float)
    N = np.zeros(3)
    CA = np.array([1.458, 0.0, 0.0])
    ang = np.radians(180 - 111.2)
    C = CA + 1.525 * np.array([np.cos(ang), np.sin(ang), 0.0])
    res = []
    for i in range(n):
        atoms = {"N": N, "CA": CA, "C": C}
        if i + 1 < n:
            N2 = place(N, CA, C, 1.329, 116.2, psi[i])
            CA2 = place(CA, C, N2, 1.458, 121.7, omega[i])
            C2 = place(C, N2, CA2, 1.525, 111.2, phi[i + 1])
            atoms["O"] = place(N2, CA, C, 1.231, 120.5, 180.0)
        else:
            atoms["O"] = place(N, CA, C, 1.231, 120.5, psi[i] + 180.0)
        res.append({"aa": seq[i], "atoms": atoms, "phi": phi[i] if i else np.nan,
                    "psi": psi[i] if i < n - 1 else np.nan})
        if i + 1 < n:
            N, CA, C = N2, CA2, C2
    for r in res:
        add_side_chain(r)
    return res


def add_side_chain(r: dict, chi1: float = -60.0) -> None:
    at = r["atoms"]
    for k in [k for k in at if k not in ("N", "CA", "C", "O")]:
        del at[k]
    if r["aa"] == "G":
        return
    at["CB"] = ideal_cb(at["N"], at["CA"], at["C"])
    if r["aa"] != "A":
        at[GAMMA.get(r["aa"], "CG")] = place(at["N"], at["CA"], at["CB"], 1.52, 113.8, chi1)


def screw_axis(res: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Axis (unit vector, point) of the screw motion mapping residue 0's backbone onto residue 1's (exact for an
    ideal helix)."""
    from .core_geom import kabsch
    X0 = np.array([res[0]["atoms"][k] for k in ("N", "CA", "C")])
    X1 = np.array([res[1]["atoms"][k] for k in ("N", "CA", "C")])
    R, t = kabsch(X0, X1)
    w, v = np.linalg.eig(R)
    u = np.real(v[:, np.argmin(np.abs(w - 1))])
    u /= np.linalg.norm(u)
    perp = t - (t @ u) * u
    p = np.linalg.lstsq(np.eye(3) - R, perp, rcond=None)[0]
    ca = np.array([r["atoms"]["CA"] for r in res])
    if (ca[-1] - ca[0]) @ u < 0:
        u = -u
    p = p + ((ca.mean(0) - p) @ u) * u
    return u, p


def rot_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def rot_axis(axis, deg: float) -> np.ndarray:
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def apply(res: list[dict], R: np.ndarray, t=(0, 0, 0)) -> list[dict]:
    t = np.asarray(t, float)
    return [{**r, "atoms": {k: R @ v + t for k, v in r["atoms"].items()}} for r in res]


def ideal_helix(seq: str, phi: float = -57.0, psi: float = -47.0) -> list[dict]:
    """Alpha helix with its axis on +z through the origin, centred at z = 0."""
    res = build_chain(seq, phi, psi)
    if len(res) < 2:
        return res
    u, p = screw_axis(res)
    R = rot_to(u, np.array([0.0, 0.0, 1.0]))
    return apply(res, R, -R @ p)


def facing(res: list[dict], axis_point_fn, target_fn) -> np.ndarray:
    """cos(angle) between each CA's radial vector from its own helix axis and the direction to a target point
    (1 = the residue points at the target). axis_point_fn(ca) and target_fn(ca) give the two reference points."""
    out = []
    for r in res:
        ca = r["atoms"]["CA"]
        rad = ca - axis_point_fn(ca)
        to = target_fn(ca) - axis_point_fn(ca)
        out.append(float(rad @ to / (np.linalg.norm(rad) * np.linalg.norm(to) + 1e-12)))
    return np.array(out)


def set_sequence(res: list[dict], seq: str) -> list[dict]:
    out = []
    for r, a in zip(res, seq):
        r2 = {**r, "aa": a, "atoms": dict(r["atoms"])}
        add_side_chain(r2)
        out.append(r2)
    return out


def to_structure(chains: dict[str, list[dict]], title: str = "synthetic") -> Structure:
    """{chain id: residues} -> Structure. Residue numbers come from r['resseq'] when present, else 1.. in order.
    B-factor from r['b'] (default 20)."""
    rows = []
    for ch, res in chains.items():
        for k, r in enumerate(res):
            num = int(r.get("resseq", k + 1))
            rn = ONE_TO_THREE.get(r["aa"], "UNK")
            for name, xyz in r["atoms"].items():
                el = GAMMA_ELEMENT.get(name, name[0])
                rows.append(("ATOM", name, "", rn, ch, num, "", tuple(np.round(xyz, 3)), 1.0,
                             float(r.get("b", 20.0)), el))
    return _build(rows, title)


def ca_loop(p0: np.ndarray, p1: np.ndarray, n: int, bulge: np.ndarray, rng=None, noise: float = 0.0) -> np.ndarray:
    """n CA positions on a quadratic Bezier from p0 to p1 bulging towards `bulge` (CA-only loop filler)."""
    t = np.linspace(0, 1, n + 2)[1:-1, None]
    mid = (p0 + p1) / 2 + bulge
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
    if rng is not None and noise:
        pts = pts + rng.normal(0, noise, pts.shape)
    return pts
