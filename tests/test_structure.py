"""Structure tools: parser round trips, geometry against analytic values, DSSP, superposition, SASA."""
import numpy as np
import pytest

from protkit import io, registry, synth_struct
from protkit.core_dssp import assign, q3_accuracy, to_q3
from protkit.core_geom import (core_superpose, dihedral, kabsch, radius_of_gyration, rmsd, rotation_angle,
                               tm_score, transform)
from protkit.core_sasa import shrake_rupley, two_sphere_sasa
from protkit.pdbio import parse_mmcif, parse_pdb, write_pdb
from protkit.synth_build import rot_axis


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_pdb_round_trip_and_loader(tmp_path):
    s, _ = synth_struct.demo_protein()
    text = write_pdb(s, models=[s.copy()])
    p = tmp_path / "x.pdb"
    p.write_text(text)
    s2 = io.load_path("pdb", p)
    assert len(s2) == len(s) and len(s2.models) == 1
    assert np.allclose(s2.xyz, s.xyz, atol=1e-3)
    assert s2.sequence("B") == s.sequence("B") and s2.chains() == ["A", "B", "C"]
    with pytest.raises(ValueError):
        io.load("pdb", b"HEADER nothing here\n")


def test_altloc_and_mmcif():
    lines = ("ATOM      1  CA AALA A   1       1.000   2.000   3.000  0.60 10.00           C\n"
             "ATOM      2  CA BALA A   1       9.000   9.000   9.000  0.40 10.00           C\n")
    s = parse_pdb(lines)
    assert len(s) == 1 and s.xyz[0, 0] == 1.0
    cif = """data_x
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 C CA GLY A 5 1.0 2.0 3.0 1.0 85.5
ATOM 2 C CA LYS A 6 4.0 2.0 3.0 1.0 70.0
#
"""
    c = parse_mmcif(cif)
    assert c.sequence() == "GK" and c.b[0] == 85.5 and c.resseq.tolist() == [5, 6]


def test_kabsch_recovers_rotation():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 3)) * 5
    R = rot_axis([1, 2, 3], 40)
    Q = P @ R.T + [3, -2, 1]
    R2, t2 = kabsch(P, Q)
    assert rmsd(transform(P, R2, t2), Q) < 1e-8
    assert rotation_angle(R2 @ R.T) < 1e-3
    assert tm_score(P, Q)[0] == pytest.approx(1.0)
    Q2 = Q.copy()
    Q2[:5] += 20
    core, *_ = core_superpose(P, Q2, 2.0)
    assert core[5:].all() and not core[:5].any()


def test_geometry_analytic():
    assert dihedral([1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1])[0] == pytest.approx(-90)
    pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    assert radius_of_gyration(pts) == pytest.approx(1.0)


def test_sasa_analytic():
    one = shrake_rupley(np.zeros((1, 3)), np.array([1.7]), 1.4, 200)
    assert one[0] == pytest.approx(4 * np.pi * 3.1 ** 2, rel=1e-6)
    xyz = np.array([[0, 0, 0], [3.0, 0, 0]])
    two = shrake_rupley(xyz, np.array([1.7, 1.7]), 1.4, 2000).sum()
    assert two == pytest.approx(two_sphere_sasa(1.7, 1.7, 3.0), rel=0.01)


def test_dssp_on_design():
    s, t = synth_struct.demo_protein()
    rl = s.residues()
    N, CA, C, O = (s.atom_coords(a, rl) for a in ("N", "CA", "C", "O"))
    ss, _ = assign(N, CA, C, O, s.sequence(), [r["chain"] for r in rl])
    assert q3_accuracy(to_q3(ss), t["q3"]) > 0.85
    assert "EEEE" in ss


def test_structure_tools_truth():
    assert metric(registry.get("ramachandran").execute(), "Dihedral error") < 0.5
    sup = registry.get("superpose").execute()
    assert metric(sup, "RMSD (core)") < 1.0 and metric(sup, "Rotation error") < 2.0
    assert metric(sup, "TM-score") > 0.7
    assert metric(registry.get("sasa").execute(), "AUC core") > 0.75
    assert metric(registry.get("contact_map").execute(), "Adjacent helix") == "4/4"
    assert metric(registry.get("pdb_summary").execute(), "Designed breaks") == "3/3"
