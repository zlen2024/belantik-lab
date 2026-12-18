"""R0 audit CLI.  .venv/Scripts/python.exe scripts/w2e_r0.py freeze | rank | log"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from word_energy.w2e import data as wd, evaluate as E, experiment as X, model as M, r0

OUT, DATA, R0 = ROOT / "experiments/w2e/dev", ROOT / "experiments/w2e/data", ROOT / "experiments/w2e/r0"


def freeze():
    arrays, manifest, vocab = wd.load(DATA)
    m = r0.freeze_manifest(OUT, DATA, R0)
    panel, stats = r0.build_panel(vocab, arrays["word_count"])
    stats["clusters"] = len(r0.clusters(panel))
    (R0 / "panel.json").write_text(json.dumps({"stats": stats, "panel": panel}, indent=1))
    print(json.dumps({"missing": m["missing"], "arms_used": m["arms_used"], **{k: v for k, v in stats.items() if k != "salt"}}, indent=1))
    print("manifest_sha256", r0.sha(R0 / "manifest.json")); print("panel_sha256", r0.sha(R0 / "panel.json"))


def rank():
    t0 = time.perf_counter()
    arrays, dmanifest, vocab = wd.load(DATA)
    idx = {w: i for i, w in enumerate(vocab)}
    man = json.loads((R0 / "manifest.json").read_text()); pj = json.loads((R0 / "panel.json").read_text())
    panel, stats = pj["panel"], pj["stats"]; arms = man["arms_used"]
    A = np.array([idx[p["anchor"]] for p in panel]); gold = [set(idx[w] for w in p["gold_in_vocab"]) for p in panel]
    cl = r0.clusters(panel)
    sims = {}  # readout -> list over seeds of anchor-rows order metrics
    per = {}
    ppmi = r0.ppmi_cosine(arrays); uni = np.broadcast_to(arrays["f_pair"], (len(A), len(vocab)))
    for name, S in (("ppmi_cos", ppmi[A]), ("unigram", uni)):
        per[name] = [np.stack(r0.metrics_from_order(r0.rank_rows(S, A), gold))] * 3
    npred = {}
    pairs, doc = arrays["dev_pairs"], arrays["dev_doc"]; log_f = np.log(arrays["f_pair"])
    for arm in arms:
        spec = M.ARMS[arm]
        for kind in ("main", "raw"):
            per.setdefault(f"{arm}:{'hell' if spec.kind=='ising' else 'cos'}" if kind == "main" else f"{arm}:raw", [])
        for seed in X.SEEDS:
            ck = man["checkpoints"][f"{arm}_s{seed}"]
            p, meta = X.load_params(ROOT / ck["path"] / "params.npz")
            G = np.asarray(M.g_matrix(arm, p))
            main = r0.hellinger_sim(p, arm) if spec.kind == "ising" else r0.cosine_sim(p["U"])
            per[f"{arm}:{'hell' if spec.kind=='ising' else 'cos'}"].append(np.stack(r0.metrics_from_order(r0.rank_rows(main[A], A), gold)))
            per[f"{arm}:raw"].append(np.stack(r0.metrics_from_order(r0.rank_rows(G[A], A), gold)))
            T = ck["T"]
            cal = log_f[None, :] + G / T
            ce = E.doc_macro(E.ce_per_pair(G, log_f, pairs, T), doc)
            assert abs(ce.mean() - ck["ce_T"]) < 1e-9, "CE parity with stored record failed"
            npred.setdefault(arm, {})[seed] = {"ce_T": float(ce.mean()),
                "mrr10_calibrated": float(r0.mrr10_doc_macro(r0.pair_ranks(cal, pairs), doc).mean()),
                "mrr10_raw_G": float(r0.mrr10_doc_macro(r0.pair_ranks(G, pairs), doc).mean())}
    # neighbor baselines
    V = len(vocab); C = np.zeros((V, V)); np.add.at(C, (arrays["train_pairs"][:, 0], arrays["train_pairs"][:, 1]), 1.0)
    alpha = 800.0; P = (C + alpha * arrays["f_pair"][None, :]) / (C.sum(1, keepdims=True) + alpha)
    cnt_ce = E.doc_macro(-np.log(P[pairs[:, 0], pairs[:, 1]]), doc)
    base = {"unigram": {"ce": float(E.doc_macro(-log_f[pairs[:, 1]], doc).mean()),
                        "mrr10": float(r0.mrr10_doc_macro(r0.pair_ranks(np.broadcast_to(arrays["f_pair"], (V, V)), pairs), doc).mean())},
            "count_alpha800": {"ce": float(cnt_ce.mean()), "mrr10": float(r0.mrr10_doc_macro(r0.pair_ranks(P, pairs), doc).mean())}}
    # synonym results
    syn = {}
    for name, runs in per.items():
        arr = np.stack(runs)  # [seed, 3 metrics, anchors]
        syn[name] = {"per_seed": {m: [float(arr[s, i].mean()) for s in range(arr.shape[0])] for i, m in enumerate(("mrr10", "hit10", "recall10"))},
                     "mean": {m: float(arr[:, i].mean()) for i, m in enumerate(("mrr10", "hit10", "recall10"))}}
    avg = lambda n: np.stack(per[n])[:, 0].mean(0)
    diffs = {"hell_vs_raw_B": r0.cluster_bootstrap(avg("B:hell") - avg("B:raw"), cl), "hell_vs_sgns_u6_cos": r0.cluster_bootstrap(avg("B:hell") - avg("sgns_u6:cos"), cl),
             "hell_vs_ppmi": r0.cluster_bootstrap(avg("B:hell") - avg("ppmi_cos"), cl), "hell_vs_unigram": r0.cluster_bootstrap(avg("B:hell") - avg("unigram"), cl),
             "B_signed_hell_vs_sgns_u6_cos": r0.cluster_bootstrap(avg("B_signed:hell") - avg("sgns_u6:cos"), cl),
             "sb11_cos_vs_sgns_u6_cos": r0.cluster_bootstrap(avg("sgns_sb11:cos") - avg("sgns_u6:cos"), cl)}
    gate = r0.decide_synonym_gate(len(panel), stats["gold_coverage_orig"], diffs["hell_vs_raw_B"], diffs["hell_vs_sgns_u6_cos"])
    # demo (descriptive): top-8 neighbours, seed 17
    demo = {}
    for arm, key in (("B", "hell"), ("sgns_u6", "cos")):
        p, _ = X.load_params(ROOT / man["checkpoints"][f"{arm}_s17"]["path"] / "params.npz")
        S = r0.hellinger_sim(p, arm) if key == "hell" else r0.cosine_sim(p["U"])
        for w in r0.DEMO:
            if w in idx:
                o = r0.rank_rows(S[[idx[w]]], np.array([idx[w]]))[0][:8]; demo[f"{arm}:{key}:{w}"] = [vocab[i] for i in o]
    res = {"synonym_gate": gate, "panel_stats": stats, "synonym": syn, "synonym_diffs": diffs, "neighbor_prediction": npred, "neighbor_baselines": base,
           "n_anchors": len(panel), "coverage_gold_orig": stats["gold_coverage_orig"], "seconds": time.perf_counter() - t0,
           "per_anchor": {name: {"mrr10_seedmean": np.stack(runs)[:, 0].mean(0).tolist()} for name, runs in per.items()}, "anchors": [p["anchor"] for p in panel]}
    (R0 / "r0_results.json").write_text(json.dumps(res, indent=1)); (R0 / "demo.json").write_text(json.dumps(demo, indent=1))
    print(json.dumps({k: res[k] for k in ("synonym_gate", "coverage_gold_orig", "n_anchors", "synonym_diffs", "neighbor_baselines")}, indent=1))
    for n, v in syn.items(): print(n, {m: round(x, 4) for m, x in v["mean"].items()})
    for a, v in npred.items(): print(a, {m: round(float(np.mean([v[s][m] for s in v])), 4) for m in ("ce_T", "mrr10_calibrated", "mrr10_raw_G")})


def anchors_dump():
    """Top-10 neighbours per anchor (all 60, including failures), seed 17, for every readout; descriptive audit trail."""
    arrays, _, vocab = wd.load(DATA); idx = {w: i for i, w in enumerate(vocab)}
    man = json.loads((R0 / "manifest.json").read_text()); panel = json.loads((R0 / "panel.json").read_text())["panel"]
    A = np.array([idx[p["anchor"]] for p in panel]); out = {}
    for arm in man["arms_used"]:
        spec = M.ARMS[arm]; p, _ = X.load_params(ROOT / man["checkpoints"][f"{arm}_s17"]["path"] / "params.npz"); G = np.asarray(M.g_matrix(arm, p))
        main = r0.hellinger_sim(p, arm) if spec.kind == "ising" else r0.cosine_sim(p["U"]); nm = "hell" if spec.kind == "ising" else "cos"
        for name, S in ((f"{arm}:{nm}", main), (f"{arm}:raw", G)):
            o = r0.rank_rows(S[A], A)[:, :10]; out[name] = {panel[i]["anchor"]: {"top10": [vocab[j] for j in o[i]], "gold": panel[i]["gold_in_vocab"], "hits": [vocab[j] for j in o[i] if vocab[j] in panel[i]["gold_in_vocab"]]} for i in range(len(A))}
    (R0 / "anchor_rankings_seed17.json").write_text(json.dumps(out, indent=1)); print("anchors", len(A), "readouts", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["freeze", "rank", "anchors"]); a = ap.parse_args()
    {"freeze": freeze, "rank": rank, "anchors": anchors_dump}[a.cmd]()
