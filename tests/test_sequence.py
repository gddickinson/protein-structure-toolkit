"""Sequence tools: properties against textbook values, TM prediction, alignment, motifs, low complexity."""
import numpy as np
import pytest

from protkit import core_seq as cs
from protkit import io, registry, synth_seq
from protkit.core_align import align_pair, aligned_pairs


def test_masses_and_extinction():
    assert cs.molecular_weight("G") == pytest.approx(75.07, abs=0.01)
    assert cs.molecular_weight("GG") == pytest.approx(132.12, abs=0.01)
    assert cs.molecular_weight("W") == pytest.approx(204.23, abs=0.01)
    assert cs.extinction_coefficient("WYCC") == (5500 + 1490, 5500 + 1490 + 125)
    assert cs.molecular_weight("") == 0.0


def test_pi_and_charge():
    assert cs.isoelectric_point("KKKKKK") > 10
    assert cs.isoelectric_point("DDDDDE") < 4
    seq, _ = synth_seq.membrane_protein()
    pi = cs.isoelectric_point(seq)
    assert abs(cs.net_charge(seq, pi)) < 1e-2
    assert cs.net_charge(seq, 2) > 0 > cs.net_charge(seq, 12)


def test_tm_prediction_recovers_planted_helices():
    seq, truth = synth_seq.membrane_protein()
    tms, _ = cs.predict_tm(seq)
    found, n, _, shift = cs.segment_overlap_scores(tms, truth["tm"])
    assert found == n == 6
    assert shift < 4
    assert cs.predict_tm("KDEKDEKDEKDEKDEKDEKDEKDE")[0] == []


def test_alignment_accuracy_and_identity():
    al = align_pair("ACDEFGHIKL", "ACDEFGHIKL")
    assert al.stats()["identity"] == 1.0 and al.a == al.b
    f = synth_seq.family()
    a, b = f["true_rows"][0], f["true_rows"][9]
    keep = [k for k in range(len(a)) if a[k] != "-" or b[k] != "-"]
    ta, tb = "".join(a[k] for k in keep), "".join(b[k] for k in keep)
    al = align_pair(f["seqs"][0], f["seqs"][9])
    truth = aligned_pairs(ta, tb)
    got = aligned_pairs(al.a, al.b)
    assert len(truth & got) / len(truth) > 0.85
    loc = align_pair("WWWWACDEFGHIKWWWW", "PPACDEFGHIKPP", local=True)
    assert loc.a.replace("-", "") == "ACDEFGHIK"
    with pytest.raises(ValueError):
        align_pair("", "A")


def test_prosite_conversion_and_search():
    assert cs.prosite_to_regex("N-{P}-[ST]-{P}.") == "N[^P][ST][^P]"
    assert cs.prosite_to_regex("<M-x(2,3)-C>") == "^M.{2,3}C$"
    hits = cs.find_motifs("AANISAANLTA", "N-{P}-[ST]-{P}")
    assert [h[0] for h in hits] == [2, 7]
    with pytest.raises(ValueError):
        cs.prosite_to_regex("N-??")
    res = registry.get("motif_search").execute().to_dict()
    planted = next(m for m in res["metrics"] if m["label"] == "Planted motifs found")
    assert planted["value"] == "4/4"


def test_low_complexity_and_disorder():
    seq, truth = synth_seq.membrane_protein()
    lc, _ = cs.low_complexity(seq)
    f1 = cs.residue_f1(cs.mask_from_segments(len(seq), lc), cs.mask_from_segments(len(seq), truth["low_complexity"]))
    assert f1 > 0.6
    _, _, dis = cs.charge_hydropathy(seq)
    d = cs.segments(dis > 0, 10)
    assert cs.residue_f1(cs.mask_from_segments(len(seq), d), cs.mask_from_segments(len(seq), truth["disordered"])) > 0.6


def test_fasta_loader(tmp_path):
    p = tmp_path / "x.fasta"
    p.write_text(">a desc\nACD EF\n12 GH*\n>b\nKL\n")
    recs = io.load_path("fasta", p)
    assert recs == [("a desc", "ACDEFGH"), ("b", "KL")]
    assert io.load("fasta", b"MKV") == [("seq1", "MKV")]
    with pytest.raises(ValueError):
        io.load("fasta", b">only header\n")
    with pytest.raises(ValueError):
        io.load("msa", b">a\nAC-D\n>b\nACD\n")


def test_window_mean_edges():
    v = np.arange(10, dtype=float)
    m = cs.window_mean(v, 3)
    assert m[5] == pytest.approx(5) and len(m) == 10
    assert cs.window_mean(np.array([]), 5).size == 0


def _brute_gotoh(a, b, o, e, local):
    """Plain-Python three-state reference (Gotoh 1982) for checking the vectorised implementation."""
    from protkit.seqdata import AA, BLOSUM62
    n, m, neg = len(a), len(b), -1e9
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    E = [[neg] * (m + 1) for _ in range(n + 1)]
    F = [[neg] * (m + 1) for _ in range(n + 1)]
    if not local:
        for j in range(1, m + 1):
            H[0][j] = -(o + (j - 1) * e)
        for i in range(1, n + 1):
            H[i][0] = -(o + (i - 1) * e)
    best = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            E[i][j] = max(H[i][j - 1] - o, E[i][j - 1] - e)
            F[i][j] = max(H[i - 1][j] - o, F[i - 1][j] - e)
            H[i][j] = max(H[i - 1][j - 1] + BLOSUM62[AA.index(a[i - 1]), AA.index(b[j - 1])], E[i][j], F[i][j])
            if local:
                H[i][j] = max(H[i][j], 0.0)
                best = max(best, H[i][j])
    return best if local else H[n][m]


def test_gotoh_matches_brute_force():
    from protkit.seqdata import AA
    rng = np.random.default_rng(3)
    for _ in range(60):
        a = "".join(rng.choice(list(AA), rng.integers(1, 25)))
        b = "".join(rng.choice(list(AA), rng.integers(1, 25)))
        o, e = [(10, 0.5), (11, 1), (5, 2), (3, 3)][rng.integers(4)]
        for local in (False, True):
            assert align_pair(a, b, o, e, local).score == pytest.approx(_brute_gotoh(a, b, o, e, local))
