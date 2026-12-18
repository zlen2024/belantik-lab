import argparse
import json, sys, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from word_energy.w2e import big, r0
OUT = big.OUT; SEEDS = (17, 29, 43)
LR = {"B": 0.03, "sgns_u6": 0.01, "sgns_sb11": 0.003, "sgns_u50": 0.01}
READ = {"B": "hellinger", "sgns_u6": "cosine_U", "sgns_sb11": "cosine_U", "sgns_u50": "cosine_U"}
parser = argparse.ArgumentParser()
parser.add_argument("--include-u100", action="store_true", help="Write a separate analysis including the Modal run")
args = parser.parse_args()
if args.include_u100:
    LR["sgns_u100"] = 0.01
    READ["sgns_u100"] = "cosine_U"
vocab, idx, elig = big.load_panel(); cl = r0.clusters(elig)
a_idx = np.array([idx[e["anchor"]] for e in elig]); gold = [set(idx[w] for w in e["gold_in_vocab"]) for e in elig]
counts = pickle.load(open(OUT / "counts.pkl", "rb")); cnt = np.array([counts[w] for w in vocab], float)
fo = r0.rank_rows(np.tile(cnt, (len(a_idx), 1)), a_idx); fm, fh, fr = r0.metrics_from_order(fo, gold)
per = {}  # (arm, readout) -> [3 metrics, anchors] seed-mean
res = {"n_anchors": len(elig), "freq_baseline": {"MRR10": float(fm.mean()), "Hit10": float(fh.mean()), "Recall10": float(fr.mean())}, "arms": {}, "ce": {}}
for arm, lr in LR.items():
    runs = [json.loads((OUT / f"runs/{arm}_s{s}_lr{lr:g}/done.json").read_text()) for s in SEEDS]
    mats = [np.load(OUT / f"runs/{arm}_s{s}_lr{lr:g}/synonym_metrics.npz") for s in SEEDS]
    res["ce"][arm] = {"report_ce_T_star": [r["ce"]["report_ce_T_star"] for r in runs], "T_star": [r["ce"]["T_star"] for r in runs], "unigram": runs[0]["ce"]["unigram_report"], "final_train_loss": [r["final_train_loss"] for r in runs]}
    res["arms"][arm] = {}
    for name in mats[0].files:
        m = np.mean([x[name] for x in mats], axis=0); per[(arm, name)] = m
        res["arms"][arm][name] = {"MRR10_seedmean": float(m[0].mean()), "Hit10_seedmean": float(m[1].mean()), "Recall10_seedmean": float(m[2].mean()),
                                  "MRR10_per_seed": [float(x[name][0].mean()) for x in mats],
                                  "gain_vs_freq_MRR10": r0.cluster_bootstrap(m[0] - fm, cl)}
prim = {a: per[(a, READ[a])][0] for a in LR}
res["B_hellinger_minus_sgns_u6_cosine"] = r0.cluster_bootstrap(prim["B"] - prim["sgns_u6"], cl)
res["B_hellinger_minus_sgns_sb11_cosine"] = r0.cluster_bootstrap(prim["B"] - prim["sgns_sb11"], cl)
res["sgns_u50_minus_sgns_u6_cosine"] = r0.cluster_bootstrap(prim["sgns_u50"] - prim["sgns_u6"], cl)
if args.include_u100:
    res["sgns_u100_minus_sgns_u50_cosine"] = r0.cluster_bootstrap(prim["sgns_u100"] - prim["sgns_u50"], cl)
res["B_rawG_minus_sgns_u6_rawG"] = r0.cluster_bootstrap(per[("B", "raw_G")][0] - per[("sgns_u6", "raw_G")][0], cl)
ctrl = json.loads((OUT / "control_w2v.json").read_text())
res["pretrained_control"] = {"MRR10": ctrl["pretrained"]["MRR10"], "gain_L95": ctrl["gain_mrr10"]["L95"]}
res["near_w2v_threshold_MRR10"] = 0.5 * ctrl["pretrained"]["MRR10"]
res["status"] = {a: ("above_floor" if res["arms"][a][READ[a]]["gain_vs_freq_MRR10"]["L95"] > 0 else "floor_not_above_frequency") for a in LR}
name = "analysis103_u100.json" if args.include_u100 else "analysis103.json"
(OUT / name).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
