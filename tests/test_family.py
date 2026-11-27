"""Family tools: MSA accuracy against the simulated alignment, trees, conservation, identity clustering."""
import numpy as np

from protkit import registry, synth_seq
from protkit.core_msa import js_conservation, progressive_msa, roc_auc, sp_score
from protkit.core_tree import Node, bootstrap, neighbour_joining, robinson_foulds, splits


def metric(res, label):
    return next(m["value"] for m in res.to_dict()["metrics"] if m["label"].startswith(label))


def test_msa_recovers_true_alignment():
    f = synth_seq.family()
    rows, _ = progressive_msa(f["seqs"])
    assert len({len(r) for r in rows}) == 1
    assert [r.replace("-", "") for r in rows] == f["seqs"]
    assert sp_score(rows, f["true_rows"]) > 0.85


def test_nj_exact_on_additive_tree():
    # additive distances from ((A:1,B:2):1,(C:1,D:3)) must give back the topology {A,B}|{C,D}
    D = np.array([[0, 3, 3, 5], [3, 0, 4, 6], [3, 4, 0, 4], [5, 6, 4, 0]], float)
    t = neighbour_joining(D, list("ABCD"))
    assert splits(t) == {frozenset("CD")}
    a, b, c, d = (Node(x) for x in "ABCD")
    true = Node(children=[Node(children=[a, b]), Node(children=[c, d])])
    assert robinson_foulds(t, true)[0] == 0


def test_bootstrap_tree_matches_simulation():
    f = synth_seq.family()
    tree, support = bootstrap(f["true_rows"], f["names"], 30)
    assert robinson_foulds(tree, f["tree"])[0] <= 2
    assert np.mean(list(support.values())) > 70


def test_conservation_finds_invariant_columns():
    from protkit.tools.family import big_family
    f = big_family()
    sc = js_conservation(f["true_rows"])
    lab = np.zeros(len(sc), bool)
    lab[sorted(f["conserved"])] = True
    assert roc_auc(sc, lab) > 0.85


def test_tools_report_truth_metrics():
    assert metric(registry.get("identity_matrix").execute(), "Adjusted Rand") > 0.9
    assert metric(registry.get("nj_tree").execute(), "True clades") == "4/4"
    assert metric(registry.get("conservation").execute(), "Spearman") > 0.7


def test_roc_auc():
    assert roc_auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert roc_auc([1, 1], [0, 1]) == 0.5
    assert np.isnan(roc_auc([1, 2], [0, 0]))
