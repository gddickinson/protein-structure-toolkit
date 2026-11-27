"""Amino-acid tables shared by the sequence tools: alphabet, masses, pKa sets, hydropathy scales, BLOSUM62, background.

All values are standard published tables (sources in each comment); nothing here is fitted to the demo data.
"""
from __future__ import annotations

import numpy as np

AA = "ARNDCQEGHILKMFPSTWYV"  # BLOSUM order
AA_INDEX = {a: i for i, a in enumerate(AA)}
GAP = "-"
ALPHA21 = AA + GAP  # 21-letter alphabet used for alignments (gap = index 20)
IDX21 = {a: i for i, a in enumerate(ALPHA21)}

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "HID": "H", "HIE": "H", "HIP": "H"}
ONE_TO_THREE = {v: k for k, v in THREE.items() if k not in ("MSE", "SEC", "HID", "HIE", "HIP")}

# Average residue masses (residue = amino acid minus water), Da; ExPASy ProtParam table.
RESIDUE_MASS = {"A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388, "E": 129.1155,
                "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594, "L": 113.1594, "K": 128.1741,
                "M": 131.1926, "F": 147.1766, "P": 97.1167, "S": 87.0782, "T": 101.1051, "W": 186.2132,
                "Y": 163.1760, "V": 99.1326}
WATER = 18.01524

# pKa sets for the isoelectric point. EMBOSS iep (Rice et al. 2000) and Lehninger (Nelson & Cox).
PKA_SETS = {
    "EMBOSS": {"Nterm": 8.6, "Cterm": 3.6, "K": 10.8, "R": 12.5, "H": 6.5, "D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1},
    "Lehninger": {"Nterm": 9.69, "Cterm": 2.34, "K": 10.5, "R": 12.4, "H": 6.0, "D": 3.86, "E": 4.25, "C": 8.33,
                  "Y": 10.07},
}
POSITIVE = ("Nterm", "K", "R", "H")

# Molar extinction at 280 nm in water (Pace et al. 1995), M^-1 cm^-1.
EXT_W, EXT_Y, EXT_CYSTINE = 5500, 1490, 125

# Kyte & Doolittle (1982) hydropathy.
KYTE_DOOLITTLE = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2,
                  "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
                  "Y": -1.3, "V": 4.2}

# Eisenberg et al. (1984) normalised consensus hydrophobicity (used for the hydrophobic moment).
EISENBERG = {"A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40,
             "I": 1.38, "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18, "T": -0.05, "W": 0.81,
             "Y": 0.26, "V": 1.08}

# Background amino-acid frequencies (BLOSUM62 target set), in AA order.
BACKGROUND = np.array([.074, .052, .045, .054, .025, .034, .054, .074, .026, .068, .099, .058, .025, .047, .039, .057,
                       .051, .013, .032, .073])
BACKGROUND = BACKGROUND / BACKGROUND.sum()

_BLOSUM62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
BLOSUM62 = np.array([[int(v) for v in row.split()] for row in _BLOSUM62.strip().splitlines()], dtype=float)


def encode(seq: str, alphabet: dict = AA_INDEX, unknown: int = -1) -> np.ndarray:
    """Letters -> integer indices (unknown letters -> `unknown`)."""
    return np.array([alphabet.get(c, unknown) for c in seq.upper()], dtype=int)


def blosum_lookup(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """BLOSUM62 score matrix for two index vectors (unknown letters, index -1, score -1)."""
    m = np.full((len(a), len(b)), -1.0)
    ok_a, ok_b = a >= 0, b >= 0
    m[np.ix_(ok_a, ok_b)] = BLOSUM62[np.ix_(a[ok_a], b[ok_b])]
    return m
