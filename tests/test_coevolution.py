"""Coevolution and variant scoring against planted couplings and simulated fitness."""
import numpy as np
import pytest

from protkit import registry
from protkit.core_coevo import apc, coevolution, precision, top_pairs
from protkit.tools.coevo import _coevo_demo_data, parse_variants, variant_scores


def test_mfdca_and_mi_find_planted_pairs():
    fam, C = _coevo_demo_data()
    tp = set(fam["pairs"])
    L = len(fam["true_rows"][0])
    for method in ("mfdca", "mi"):
        S, meff = coevolution(fam["true_rows"], method)
        assert meff > L
        assert precision(top_pairs(S, L // 5), tp) >= 0.8


def test_apc_removes_row_effect():
    rng = np.random.default_rng(0)
    a = rng.uniform(1, 2, 10)
    S = np.outer(a, a)
    assert np.abs(apc(S)).max() < np.abs(S).max() * 0.2


def test_coevolution_input_checks():
    with pytest.raises(ValueError):
        coevolution(["ACD", "AC"])
    with pytest.raises(ValueError):
        coevolution(["ACD"])


def test_variant_scores_track_simulated_fitness():
    res = registry.get("variant_effect").execute().to_dict()
    m = {x["label"]: x["value"] for x in res["metrics"]}
    assert m["Spearman vs true fitness"] > 0.4
    assert m["AUC damaging (conservation)"] > m["AUC damaging (BLOSUM62 only)"] + 0.1


def test_variant_parsing_and_scores():
    assert parse_variants("A23V, p.G45D") == [("A", 23, "V"), ("G", 45, "D")]
    with pytest.raises(ValueError):
        parse_variants("23V")
    rows = ["ACDW", "ACDW", "ACEW", "SCDW"]
    cols, S, cons, wt = variant_scores(rows)
    assert cols == [0, 1, 2, 3]
    assert S[1, 0] < S[0, 15]  # C->A at an invariant Cys is worse than A->S seen in the family
