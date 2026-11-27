"""Ion-channel and model tools: pore radius, electrostatics, hydrophobic moment, AlphaFold confidence, pockets."""
import json

import numpy as np
import pytest

from protkit import registry, synth_struct
from protkit.core_helix import dipole, moment
from protkit.core_pore import constrictions, pore_profile, vdw_radii
from protkit.pdbio import load_pae
from protkit.tools.models import pae_domains


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_pore_profile_matches_designed_constrictions():
    s, t = synth_struct.pore()
    pr = pore_profile(s.xyz, vdw_radii(s.element), step=0.25)
    pos = pr["centres"] @ pr["axis"]
    cons = constrictions(pos, pr["radius"], 3.5)
    gate = min(cons, key=lambda c: abs(c[1] - t["gate_z"]))
    ring = min(cons, key=lambda c: abs(c[1] - t["ring_z"]))
    assert gate[2] == pytest.approx(t["gate_radius"], abs=0.1)
    assert abs(gate[1] - t["gate_z"]) < 1.0
    assert ring[2] == pytest.approx(t["ring_radius"], abs=0.15)
    assert abs(abs(pr["axis"][2]) - 1) < 1e-6


def test_pore_on_empty_input():
    with pytest.raises(ValueError):
        pore_profile(np.zeros((2, 3)), np.ones(2))


def test_electrostatics_rings_and_dipole():
    res = registry.get("electrostatics").execute()
    assert metric(res, "Acidic ring").startswith("yes") and metric(res, "Basic ring").startswith("yes")
    p, d = dipole([1, -1], np.array([[0, 0, 1.0], [0, 0, 0]]), centre=np.zeros(3))
    assert d == pytest.approx(4.803)


def test_hydrophobic_moment():
    amph = "".join("L" if np.cos(np.radians(n * 100)) > 0.3 else "K" for n in range(18))
    assert moment(amph)[0] > 0.6
    assert moment("L" * 18)[0] < 0.1
    res = registry.get("helix_moment").execute()
    assert metric(res, "Planted amphipathic") == "1/1"
    assert metric(res, "TM helix called") == "0 %"


def test_alphafold_confidence_and_pae(tmp_path):
    s, pae, t = synth_struct.af_model()
    plddt = np.array([s.b[r["atoms"]["CA"]] for r in s.residues()])
    lab = pae_domains(pae, plddt)
    m = t["domain"] >= 0
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(t["domain"][m], lab[m]) > 0.95
    raw = json.dumps([{"predicted_aligned_error": pae.tolist()}])
    assert np.allclose(load_pae(raw), pae)
    assert np.allclose(load_pae(json.dumps({"pae": [[0, 1], [1, 0]]})), [[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        load_pae("{}")
    res = registry.get("alphafold_confidence").execute()
    assert metric(res, "Low-confidence F1") > 0.9 and metric(res, "Domain ARI") > 0.95


def test_pockets_find_designed_cavity():
    res = registry.get("pockets").execute()
    assert metric(res, "Centre error") < 4.0
    assert metric(res, "Precision") > 0.8
