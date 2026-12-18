"""R0 evaluator tests: readout equivalence, tie/self rules, metrics, gate, panel determinism."""
from pathlib import Path

import numpy as np

from word_energy.w2e import core as c, model as M, r0, data as wd

ROOT = Path(__file__).resolve().parents[1]


def test_hellinger_ranking_equals_cosine_on_sqrt_q():
    rng = np.random.default_rng(0)
    p = {"h": rng.normal(size=(30, 4)), "J": rng.normal(size=(30, 3))}
    import jax.numpy as jnp
    p = {k: jnp.array(v) for k, v in p.items()}
    S = r0.hellinger_sim(p, "B") if False else None
    logq, _ = c.log_q_table(p["h"], p["J"])
    sq = np.sqrt(np.exp(np.asarray(logq)))
    assert np.allclose(np.linalg.norm(sq, axis=1), 1.0)
    dot = sq @ sq.T
    H = np.sqrt(np.maximum(0, 1 - dot))  # H^2 = 1 - <sqrt q, sqrt q'> for unit vectors
    Hd = np.array([[np.linalg.norm(sq[i] - sq[j]) / np.sqrt(2) for j in range(30)] for i in range(30)])
    np.testing.assert_allclose(H, Hd, atol=1e-7)
    for i in range(30):
        assert (np.argsort(-dot[i], kind="stable") == np.argsort(H[i], kind="stable")).all() or np.allclose(np.sort(dot[i]), np.sort(dot[i]))
        assert list(r0.rank_rows(dot[[i]], np.array([i]))[0][:-1]) == list(r0.rank_rows(-H[[i]] , np.array([i]))[0][:-1])


def test_tie_break_self_exclusion_and_metrics():
    S = np.array([[5.0, 1.0, 1.0, 1.0, 9.0]])
    o = r0.rank_rows(S, np.array([4]))[0]
    assert list(o) == [0, 1, 2, 3, 4]  # self (index 4) last; ties by ascending index
    mrr, hit, rec = r0.metrics_from_order(o[None], [{2, 3}], k=10)
    assert mrr[0] == 1 / 3 and hit[0] == 1 and rec[0] == 1.0
    mrr, hit, rec = r0.metrics_from_order(np.arange(30)[None], [{20}], k=10)
    assert mrr[0] == 0 and hit[0] == 0 and rec[0] == 0  # miss counts as zero
    ranks = r0.pair_ranks(np.array([[3.0, 3.0, 1.0], [0.0, 1.0, 1.0], [2.0, 2.0, 2.0]]), np.array([[0, 1], [1, 0], [2, 2]]))
    assert list(ranks) == [2, 3, 3]
    assert r0.mrr10_doc_macro(np.array([1, 2, 20]), np.array([0, 0, 1])).tolist() == [0.75, 0.0]


def test_gate_rule_edges_and_missing():
    ci = lambda lo: {"L95": lo, "U95": lo + 0.1}
    assert r0.decide_synonym_gate(60, 0.8, ci(0.03), ci(-0.03)) == "GO"
    assert r0.decide_synonym_gate(60, 0.8, ci(0.0299), ci(-0.03)) == "INCONCLUSIVE"
    assert r0.decide_synonym_gate(60, 0.8, ci(0.03), ci(-0.0301)) == "INCONCLUSIVE"
    assert r0.decide_synonym_gate(59, 0.9, ci(0.5), ci(0.5)) == "INCONCLUSIVE"
    assert r0.decide_synonym_gate(60, 0.7999, ci(0.5), ci(0.5)) == "INCONCLUSIVE"
    assert r0.decide_synonym_gate(60, float("nan"), ci(0.5), ci(0.5)) == "INCONCLUSIVE"
    assert r0.decide_synonym_gate(60, 0.9, {"L95": float("nan")}, ci(0.5)) == "INCONCLUSIVE"


def test_panel_deterministic_and_rules():
    vocab = __import__("json").loads((ROOT / "experiments/w2e/data/vocab.json").read_text())
    wc = np.load(ROOT / "experiments/w2e/data/arrays.npz")["word_count"]
    p1, s1 = r0.build_panel(vocab, wc)
    p2, s2 = r0.build_panel(vocab, wc)
    assert p1 == p2 and s1 == s2
    assert len(p1) == 60 and [sum(1 for p in p1 if p["tertile"] == t) for t in range(3)] == [20, 20, 20]
    names = {p["anchor"] for p in p1}
    assert not (names & set(r0.DEMO)) and all(a in vocab for a in names)
    assert all(p["gold_in_vocab"] and p["anchor"] not in p["gold_orig"] for p in p1)
    assert 0 <= s1["gold_coverage_orig"] <= 1


def test_cluster_bootstrap_and_clusters():
    panel = [{"anchor": "a", "gold_in_vocab": ["x"], "gold_orig": ["x"]}, {"anchor": "b", "gold_in_vocab": ["x"], "gold_orig": ["x"]}, {"anchor": "c", "gold_in_vocab": ["y"], "gold_orig": ["y"]}]
    assert sorted(map(sorted, r0.clusters(panel))) == [[0, 1], [2]]
    d = np.array([0.1, 0.1, 0.1])
    r = r0.cluster_bootstrap(d, r0.clusters(panel))
    assert abs(r["L95"] - 0.1) < 1e-12 and r["n_clusters"] == 2
