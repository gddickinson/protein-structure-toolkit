"""Coevolution (MI-APC and mean-field DCA contact prediction) and conservation-based variant-effect scoring."""
from __future__ import annotations

import re
from functools import cache

import numpy as np

from .. import synth_seq, synth_struct
from ..core_coevo import coevolution, precision, top_pairs
from ..core_geom import contacts, distance_matrix
from ..core_msa import column_freqs, onehot, roc_auc, sequence_weights
from ..registry import Param, Tool, register
from ..results import Result
from ..seqdata import AA, BACKGROUND, BLOSUM62
from .common import records, series, unpack
from .family import MSA_HELP, big_family


@cache
def _coevo_demo_data():
    res, info = synth_struct.bundle()
    st = synth_struct.to_structure({"A": res})
    r = st.residues()
    CA, CB = st.atom_coords("CA", r), st.atom_coords("CB", r)
    CB = np.where(np.isnan(CB), CA, CB)
    C = contacts(distance_matrix(CB), 8.0, 6)
    fam = synth_seq.coevolving_family(sorted(C), len(r), n_seq=300, pair_noise=0.4)
    return fam, C


def _demo_coevo():
    fam, C = _coevo_demo_data()
    return {"data": list(zip(fam["names"], fam["true_rows"])), "truth": {"pairs": set(fam["pairs"]), "contacts": C}}


def _run_coevo(data, method, min_sep, top, identity):
    recs, truth = unpack(data)
    rows = [r for _, r in records(recs)]
    S, meff = coevolution(rows, method, identity)
    L = len(rows[0])
    n_top = max(1, {"L/5": L // 5, "L/2": L // 2, "L": L}[top])
    pairs = top_pairs(S, n_top, min_sep)
    res = Result(title=f"Coevolution ({'mean-field DCA' if method == 'mfdca' else 'mutual information'} + APC)")
    res.metric("Effective sequences", meff, "", "Sum of weights after down-weighting >= identity-cut clusters. "
               f"Contact prediction needs roughly Meff > L (here L = {L}); more is better.")
    res.metric("Meff / L", meff / L, "", "Rule of thumb: > 1 for a useful signal, > 5 for reliable contacts.")
    if meff < L:
        res.note(f"**Warning:** Meff ({meff:.0f}) is below the alignment length ({L}): too few independent sequences "
                 "for reliable contact prediction; the top pairs below are mostly noise.")
    other = "mi" if method == "mfdca" else "mfdca"
    if truth.get("pairs"):
        tp = {(min(a, b), max(a, b)) for a, b in truth["pairs"]}
        res.metric(f"Precision top-{top} (planted)", precision(pairs, tp), "", "Fraction of the top-ranked pairs that "
                   "are planted coevolving pairs.")
        res.metric(f"Precision top-{top} (contacts)", precision(pairs, truth["contacts"] | tp), "",
                   "Fraction of the top-ranked pairs that are residue contacts (C-beta < 8 Å, |i-j| >= 6) in the "
                   "structure the family was built on.")
        S2, _ = coevolution(rows, other, identity)
        res.metric(f"{other.upper()} precision (planted)", precision(top_pairs(S2, n_top, min_sep), tp), "",
                   "The other method on the same alignment, for comparison.")
        ks = np.arange(1, L + 1)
        res.plot("Precision vs number of top pairs", [
            series(ks, [precision(top_pairs(S, int(k), min_sep), tp) for k in ks], method.upper()),
            series(ks, [precision(top_pairs(S2, int(k), min_sep), tp) for k in ks], other.upper())],
            "top pairs considered", "precision (planted pairs)",
            caption=f"{len(tp)} pairs were planted, so precision must fall once more than {len(tp)} pairs are taken.")
    img = S.copy()
    img[np.tril_indices(L)] = np.nan
    vmax = float(pairs[-1][2]) if pairs and pairs[-1][2] > 0 else float(np.nanmax(img))
    if truth.get("contacts"):
        cm = np.zeros((L, L))
        for i, j in truth["contacts"]:
            cm[j, i] = vmax * 0.6
        img = np.where(np.isnan(img), cm, img)
    res.image("Coupling map", img, "Upper triangle: APC-corrected coupling scores (colour saturates at the weakest "
              "listed pair); lower triangle (demo): true contacts. Circles: top-ranked pairs (mirrored below).",
              cmap="magma", vmin=0, vmax=vmax,
              overlay=[{"x": [j for _, j, _ in pairs] + [i for i, _, _ in pairs],
                        "y": [i for i, _, _ in pairs] + [j for _, j, _ in pairs], "color": "#3dff8f", "r": 1.2}])
    first = rows[0]
    res.table("Top pairs", ["i", "j", "residues (row 1)", "score"] + (["planted?", "contact?"] if truth else []),
              [[i + 1, j + 1, f"{first[i]}{i + 1}-{first[j]}{j + 1}", round(s, 4)] +
               ([(i, j) in {(min(a, b), max(a, b)) for a, b in truth["pairs"]}, (i, j) in truth["contacts"]]
                if truth else []) for i, j, s in pairs])
    res.note("**Reading it.** Strongly coupled pairs far apart in sequence are predicted 3-D contacts: use them to "
             "check a model, find interfaces or guide crosslinking / double-mutant cycles. Scores are relative; "
             "trust the top ~L/5 pairs only when Meff/L is comfortably above 1.")
    return res


register(Tool(
    id="coevolution", title="Coevolution contacts (MI-APC, mean-field DCA)", area="Coevolution & variants",
    level="advanced",
    summary="Predict residue contacts from correlated mutations in a family alignment (mfDCA or mutual information).",
    help="""**What it does.** Finds pairs of alignment columns whose residues change together across a protein
family. Such pairs are usually in contact in the 3-D structure (they must stay compatible), so the top pairs act as
predicted contacts.

**When to use it.** Checking or building models of proteins without a structure, mapping subunit interfaces,
choosing pairs for crosslinking or double-mutant cycle experiments. (AlphaFold's MSA module exploits the same
signal.)

**How it works.** Sequences are reweighted (1 / number of neighbours >= 80 % identical). Mutual information
`MI_ij = sum_ab f_ij(a,b) ln[f_ij(a,b) / (f_i(a) f_j(b))]` measures any correlation, direct or indirect. Mean-field
DCA (Morcos et al. 2011) instead inverts the connected correlation matrix `C = f_ij - f_i f_j` (pseudocount 0.5) to
get direct couplings `e_ij = -C^-1`, removing chains of indirect correlation; each pair is scored by the Frobenius
norm of its zero-sum-gauge coupling block. Both scores get the average product correction
`S_ij - S_i. S_.j / S..` (Dunn et al. 2008), which removes phylogenetic and entropic background.

**Pitfalls.** Needs many diverse sequences (Meff > L at least). Homo-oligomer contacts and alternative
conformations appear as false positives against a single-chain structure. Pseudo-likelihood DCA (plmDCA, CCMpred)
and deep-learning methods are more accurate; mfDCA is the simplest correct baseline.

**On the demo data.** 300 sequences of 72 residues evolved on a random tree over a synthetic four-helix bundle;
14 residue pairs that are inter-helix contacts in that bundle coevolve through compatible pair states (charge pairs,
large/small swaps), with 40 % of pair events uncoupled noise. Both methods recover these clean planted pairs; real
families are much harder (no phylogenetic structure on couplings, indirect chains, sparse sampling).""",
    input_kind="msa", run=_run_coevo, demo=_demo_coevo, input_help=MSA_HELP + " Use hundreds of sequences.",
    params=[Param("method", "Method", "choice", "mfdca", "mfdca = mean-field direct coupling analysis (separates "
                  "direct from indirect correlation); mi = mutual information (simpler, more indirect false hits).",
                  choices=["mfdca", "mi"]),
            Param("min_sep", "Minimum sequence separation", "int", 6, "Ignore pairs closer than this in sequence "
                  "(near-diagonal pairs are trivially in contact).", 1, 24, 1, unit="res"),
            Param("top", "Top pairs reported", "choice", "L/5", "How many top pairs to list and score, as a fraction "
                  "of the alignment length L (L/5 is the usual benchmark).", choices=["L/5", "L/2", "L"]),
            Param("identity", "Reweighting identity", "float", 0.8, "Sequences at least this identical share their "
                  "weight (0.8 is standard).", 0.5, 1.0, 0.05)],
    references=["Morcos F. et al. (2011) Direct-coupling analysis of residue coevolution captures native contacts "
                "across many protein families. PNAS 108:E1293-E1301.",
                "Dunn S.D., Wahl L.M., Gloor G.B. (2008) Mutual information without the influence of phylogeny or "
                "entropy dramatically improves residue contact prediction. Bioinformatics 24:333-340.",
                "Weigt M. et al. (2009) Identification of direct residue contacts in protein-protein interaction by "
                "message passing. PNAS 106:67-72."],
    tags=["DCA", "mutual information", "contacts", "coevolution", "APC", "Potts"]))


# ----------------------------------------------------------------------------------------------- variants
def parse_variants(text: str) -> list[tuple[str, int, str]]:
    out = []
    for tok in re.split(r"[,;\s]+", text.strip()):
        if not tok:
            continue
        bare = tok[2:] if tok[:2].lower() == "p." else tok
        m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", bare.upper())
        if not m:
            raise ValueError(f"cannot read variant {tok!r}: use e.g. A23V or p.G45D")
        out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out


def variant_scores(rows: list[str], pseudo: float = 1.0, identity: float = 0.8):
    """For the first row (query): column index per query residue and a (n_query, 20) matrix of
    ln[(f_mut + pseudo q_mut) / (f_wt + pseudo q_wt)] (weighted, gap-free frequencies) plus conservation."""
    X = onehot(rows).astype(int)
    w = sequence_weights(X, identity)
    f = column_freqs(X, w)[:, :20]
    occ = f.sum(1, keepdims=True)
    meff = w.sum()
    p = (f * meff + pseudo * BACKGROUND) / (occ * meff + pseudo)
    q = rows[0]
    cols = [j for j, c in enumerate(q) if c != "-"]
    wt = [AA.index(q[j]) if q[j] in AA else -1 for j in cols]
    L = np.log(p[cols])
    score = L - np.array([L[k, a] if a >= 0 else np.nan for k, a in enumerate(wt)])[:, None]
    H = -(np.where(p[cols] > 0, p[cols] * np.log2(p[cols]), 0)).sum(1)
    return cols, score, 1 - H / np.log2(20), np.array(wt)


def _demo_var():
    f = big_family()
    prefs = f["prefs"]
    q = f["true_rows"][0]
    eps = 1e-3
    true = np.log(prefs + eps) - np.log(prefs[np.arange(len(q)), [AA.index(c) for c in q]] + eps)[:, None]
    k = int(np.argmax(f["rates"]))
    alt = AA[int(np.argsort(-prefs[k])[0 if AA[int(np.argmax(prefs[k]))] != q[k] else 1])]
    listed = f"G13D, T41A, Y44F, W78R, {q[k]}{k + 1}{alt}"
    return {"data": list(zip(f["names"], f["true_rows"])),
            "truth": {"score": true, "deleterious": prefs < 0.01, "variants": listed}}


def _run_var(data, variants, pseudo, threshold):
    recs, truth = unpack(data)
    rows = [r for _, r in records(recs)]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("rows differ in length: need an alignment whose first row is your protein")
    cols, S, cons, wt = variant_scores(rows, pseudo)
    n = len(cols)
    query = rows[0].replace("-", "")
    listed = parse_variants(variants or truth.get("variants", ""))
    table = []
    for a, pos, b in listed:
        if pos < 1 or pos > n:
            raise ValueError(f"position {pos} is outside the query (1-{n})")
        if query[pos - 1] != a:
            raise ValueError(f"query has {query[pos - 1]} at {pos}, not {a}")
        s = float(S[pos - 1, AA.index(b)])
        table.append([f"{a}{pos}{b}", round(s, 2), "likely damaging" if s < threshold else "likely tolerated",
                      round(float(cons[pos - 1]), 2), int(BLOSUM62[AA.index(a), AA.index(b)])])
    res = Result(title="Variant effect from conservation")
    res.metric("Query length", n, "res", "Residues of the first row (the protein whose variants are scored).")
    mask = np.ones_like(S, bool)
    mask[np.arange(n), np.where(wt >= 0, wt, 0)] = False
    res.metric("Substitutions called damaging", f"{int((S[mask] < threshold).sum())}/{int(mask.sum())}", "",
               f"All possible single substitutions with log-odds below {threshold:g}.")
    if "score" in truth:
        from scipy.stats import spearmanr
        tr, dl = truth["score"][mask], truth["deleterious"][mask]
        res.metric("Spearman vs true fitness", spearmanr(S[mask], tr).statistic, "", "Rank correlation with the "
                   "simulated per-site preference ratio (the 'true' effect of each substitution).")
        res.metric("AUC damaging (conservation)", roc_auc(-S[mask], dl), "", "Ability to separate substitutions to "
                   "residues the simulated site does not tolerate (preference < 1 %) from tolerated ones.")
        bl = np.array([[BLOSUM62[a, b] if a >= 0 else 0 for b in range(20)] for a in wt])
        res.metric("AUC damaging (BLOSUM62 only)", roc_auc(-bl[mask], dl), "", "Baseline that ignores the family: "
                   "the same substitution scores the same everywhere.")
    k = max(1, min(8, round(n / 40)))  # stretch rows so the 20 x n map is not a thin strip
    img = np.repeat(S.T, k, axis=0)
    res.image("Mutational landscape", np.clip(img, -8, 2), "Rows: substitute residue A R N D C Q E G H I L K M F P S "
              "T W Y V (top to bottom); columns: query position. Blue = predicted damaging, red = tolerated or "
              "enriched; circles = listed variants.", cmap="diverging", vmin=-6, vmax=6,
              overlay=[{"x": [p - 1 for _, p, _ in listed], "y": [AA.index(b) * k + k // 2 for _, _, b in listed],
                        "color": "#3dff8f", "r": 1.5 + k / 3}])
    res.plot("Per-position tolerance", [series(np.arange(1, n + 1), np.nanmean(np.where(mask, S, np.nan), 1),
                                               "mean log-odds of all substitutions", "bar"),
                                        series(np.arange(1, n + 1), cons * -6, "conservation x -6",
                                               color="var(--accent2)")],
             "query position", "log-odds", caption="Positions where every substitution scores low are intolerant.")
    if table:
        res.table("Listed variants", ["variant", "log-odds", "call", "conservation", "BLOSUM62"], table)
    worst = np.dstack(np.unravel_index(np.argsort(np.where(mask, S, np.inf), axis=None)[:25], S.shape))[0]
    res.table("Most damaging substitutions", ["variant", "log-odds", "conservation"],
              [[f"{query[i]}{i + 1}{AA[j]}", round(float(S[i, j]), 2), round(float(cons[i]), 2)] for i, j in worst])
    res.note("**Reading it.** Conservation-based scores (SIFT-like) flag substitutions to residues the family never "
             "uses at that position. They miss gain-of-function variants (common in channelopathies: PIEZO1 "
             "xerocytosis mutations increase activity) and need a deep, well-aligned family.")
    return res


register(Tool(
    id="variant_effect", title="Variant effect from conservation", area="Coevolution & variants", level="advanced",
    summary="Score missense variants of a protein by the family's per-position amino-acid preferences (log-odds).",
    help="""**What it does.** For the protein in the first row of an alignment, scores every possible single amino-acid
substitution (and any you list) by how acceptable the new residue is at that position across the family.

**When to use it.** Triage of missense variants from patients or screens (e.g. channelopathy variants in IP3R1 or
PIEZO1), choosing silent vs disruptive mutations for experiments, explaining a mutant phenotype.

**How it works.** Weighted column frequencies f (redundancy-weighted) are mixed with background frequencies q
(pseudocount) and the score is the log-odds `s = ln[(f_mut + lambda q_mut) / (f_wt + lambda q_wt)]`, an
independent-site model in the spirit of SIFT (Ng & Henikoff 2003). Strongly negative = the family avoids the new
residue at that position. BLOSUM62 is shown as a family-independent baseline.

**Pitfalls.** Independent-site models ignore pairwise epistasis (EVmutation and EVE add it) and structure.
Gain-of-function and dominant-negative effects are not predicted. Too few or too similar sequences make every
change look damaging. Positions are numbered along the first row with gaps removed.

**On the demo data.** The 60-sequence family evolved from known per-site preferences, so every substitution has a
true effect (preference ratio); the score is checked by rank correlation and AUC, against a BLOSUM-only baseline.""",
    input_kind="msa", run=_run_var, demo=_demo_var,
    input_help=MSA_HELP + " Put your protein first; variants use its numbering.",
    params=[Param("variants", "Variants", "str", "", "Comma-separated missense variants in the first row's numbering, "
                  "e.g. A23V, G45D (empty = only the overview; the demo lists five)."),
            Param("pseudo", "Pseudocount weight", "float", 1.0, "How many 'background' sequences are mixed in; larger "
                  "= more cautious scores for small families.", 0.01, 20, 0.1),
            Param("threshold", "Damaging threshold", "float", -3.0, "Log-odds below which a substitution is called "
                  "likely damaging (-3 = about 20 times less frequent than the wild-type residue).", -10, 0, 0.5)],
    references=["Ng P.C., Henikoff S. (2003) SIFT: predicting amino acid changes that affect protein function. Nucleic "
                "Acids Res 31:3812-3814.",
                "Hopf T.A. et al. (2017) Mutation effects predicted from sequence co-variation. Nat Biotechnol "
                "35:128-135."],
    tags=["missense", "SIFT", "pathogenicity", "PSSM", "log-odds", "channelopathy"]))
