"""Helix amphipathicity and simple electrostatics.

Hydrophobic moment (Eisenberg, Weiss & Terwilliger 1982): for a window of N residues with hydrophobicities h_n at
angles n * delta (delta = 100 deg for an alpha helix), muH = |sum h_n (cos n delta, sin n delta)| / N.

Electrostatics-lite: formal charges at a given pH on charge centres (side-chain terminal atoms), net charge, dipole
moment, charge per slab along an axis, and a screened Coulomb (Debye-Hueckel) potential in a uniform dielectric:
phi(r) = l_B * sum q_i exp(-r_i / lambda_D) / r_i in units of kT/e, with Bjerrum length l_B = 7.1 Å (water, 25 C)
and Debye length lambda_D = 3.04 / sqrt(I [M]) Å.
"""
from __future__ import annotations

import numpy as np

from .core_seq import clean
from .seqdata import EISENBERG, PKA_SETS

# ----------------------------------------------------------------------------------------------- hydrophobic moment


def moment(seq: str, delta_deg: float = 100.0, scale: dict = EISENBERG) -> tuple[float, float, float]:
    """(muH per residue, mean hydrophobicity <H>, direction of the hydrophobic face in degrees)."""
    s = clean(seq)
    if not s:
        return 0.0, 0.0, 0.0
    h = np.array([scale.get(c, 0.0) for c in s])
    ang = np.radians(delta_deg) * np.arange(len(s))
    v = np.array([(h * np.cos(ang)).sum(), (h * np.sin(ang)).sum()])
    return float(np.linalg.norm(v) / len(s)), float(h.mean()), float(np.degrees(np.arctan2(v[1], v[0])) % 360)


def moment_profile(seq: str, window: int = 18, delta_deg: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """muH and <H> for the window centred on each residue (edge windows are clipped to fit)."""
    s = clean(seq)
    n = len(s)
    mu, hm = np.zeros(n), np.zeros(n)
    w = min(window, n)
    for i in range(n):
        lo = max(0, min(i - w // 2, n - w))
        mu[i], hm[i], _ = moment(s[lo:lo + w], delta_deg)
    return mu, hm


def classify_window(mu: float, h: float, mu_min: float = 0.35, kd_tm: float | None = None) -> str:
    """Heuristic reading of an (muH, <H>) point in the spirit of the Eisenberg (1984) plot: thresholds are this
    toolkit's choices, not fitted boundaries."""
    if h >= 0.42 and mu < 0.3:
        return "TM-like"
    if mu >= mu_min:
        return "amphipathic"
    return "globular/mixed"


# ----------------------------------------------------------------------------------------------- electrostatics
CHARGE_ATOMS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2"), "LYS": ("NZ",), "ARG": ("NH1", "NH2", "NE"),
                "HIS": ("ND1", "NE2")}
SIDE_PKA = {"ASP": "D", "GLU": "E", "LYS": "K", "ARG": "R", "HIS": "H"}


def residue_charges(structure, ph: float = 7.0, pka_set: str = "EMBOSS", termini: bool = True):
    """[(residue index, charge, xyz of the charge centre)] for titratable groups (Henderson-Hasselbalch fractions).
    The centre is the mean of the terminal charged atoms when present, else the outermost side-chain atom."""
    pk = PKA_SETS[pka_set]
    res = structure.residues()
    out = []
    for k, r in enumerate(res):
        rn = r["resname"]
        if rn in SIDE_PKA:
            key = SIDE_PKA[rn]
            q = 1 / (1 + 10 ** (ph - pk[key])) if key in "KRH" else -1 / (1 + 10 ** (pk[key] - ph))
            names = [a for a in CHARGE_ATOMS[rn] if a in r["atoms"]]
            if names:
                xyz = structure.xyz[[r["atoms"][a] for a in names]].mean(0)
            else:
                side = [i for a, i in r["atoms"].items() if a not in ("N", "CA", "C", "O")]
                ca = structure.xyz[r["atoms"].get("CA", side[0] if side else 0)]
                xyz = structure.xyz[max(side, key=lambda i: np.linalg.norm(structure.xyz[i] - ca))] if side else ca
            out.append((k, q, xyz))
    if termini and res:
        chains = {}
        for k, r in enumerate(res):
            chains.setdefault(r["chain"], []).append(k)
        for ks in chains.values():
            first, last = res[ks[0]], res[ks[-1]]
            if "N" in first["atoms"]:
                out.append((ks[0], 1 / (1 + 10 ** (ph - pk["Nterm"])), structure.xyz[first["atoms"]["N"]]))
            if "C" in last["atoms"]:
                out.append((ks[-1], -1 / (1 + 10 ** (pk["Cterm"] - ph)), structure.xyz[last["atoms"]["C"]]))
    return out


def dipole(q: np.ndarray, xyz: np.ndarray, centre: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Dipole vector (e·Å) about `centre` (default: centre of geometry of the charges) and magnitude in Debye
    (1 e·Å = 4.803 D). For a charged molecule the dipole depends on the chosen centre."""
    q, xyz = np.asarray(q, float), np.asarray(xyz, float)
    c = xyz.mean(0) if centre is None else centre
    p = (q[:, None] * (xyz - c)).sum(0)
    return p, float(np.linalg.norm(p) * 4.803)


def debye_length(ionic_strength_m: float) -> float:
    return 3.04 / np.sqrt(max(ionic_strength_m, 1e-6))


def potential(points: np.ndarray, q: np.ndarray, xyz: np.ndarray, ionic_strength_m: float = 0.15,
              bjerrum: float = 7.1, min_dist: float = 2.0) -> np.ndarray:
    """Screened Coulomb potential (kT/e) at each point; distances below `min_dist` Å are clamped."""
    d = np.linalg.norm(np.asarray(points)[:, None, :] - np.asarray(xyz)[None, :, :], axis=-1)
    d = np.maximum(d, min_dist)
    lam = debye_length(ionic_strength_m)
    return bjerrum * (np.asarray(q)[None, :] * np.exp(-d / lam) / d).sum(1)
