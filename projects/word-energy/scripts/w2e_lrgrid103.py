"""LR grid for sgns_u50 (prereg W2E_CORPUS_SCALE_PREREG sec 9). Selection on dev CE only; panel reported after."""
import json, sys, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from word_energy.w2e import big, r0
OUT = big.OUT; SEEDS = (17, 29, 43); GRID = (0.001, 0.003, 0.01); TIE = 0.005
vocab, idx, elig = big.load_panel(); cl = r0.clusters(elig)
a_idx = np.array([idx[e["anchor"]] for e in elig]); gold = [set(idx[w] for w in e["gold_in_vocab"]) for e in elig]
counts = pickle.load(open(OUT / "counts.pkl", "rb")); cnt = np.array([counts[w] for w in vocab], float)
fm = r0.metrics_from_order(r0.rank_rows(np.tile(cnt, (len(a_idx), 1)), a_idx), gold)[0]
res = {"grid": GRID, "selection_rule": "lowest seed-mean min_T fit CE on 2k dev pairs; ties within 0.005 nat -> larger LR", "lr": {}}
for lr in GRID:
    runs = [json.loads((OUT / f"runs/sgns_u50_s{s}_lr{lr:g}_gpu/done.json").read_text()) for s in SEEDS]
    mats = [np.load(OUT / f"runs/sgns_u50_s{s}_lr{lr:g}_gpu/synonym_metrics.npz") for s in SEEDS]
    e = {"fit_ce_min_T": [min(r["ce"]["fit_mean"]) for r in runs], "report_ce_T_star": [r["ce"]["report_ce_T_star"] for r in runs],
         "T_star": [r["ce"]["T_star"] for r in runs], "final_train_loss": [r["final_train_loss"] for r in runs], "readouts": {}}
    e["fit_ce_seedmean"] = float(np.mean(e["fit_ce_min_T"]))
    for name in mats[0].files:
        m = np.mean([x[name] for x in mats], axis=0)
        e["readouts"][name] = {"MRR10_seedmean": float(m[0].mean()), "Hit10_seedmean": float(m[1].mean()), "Recall10_seedmean": float(m[2].mean()),
                               "MRR10_per_seed": [float(x[name][0].mean()) for x in mats], "gain_vs_freq_MRR10": r0.cluster_bootstrap(m[0] - fm, cl)}
    res["lr"][f"{lr:g}"] = e
best = min(res["lr"][f"{lr:g}"]["fit_ce_seedmean"] for lr in GRID)
sel = max(lr for lr in GRID if res["lr"][f"{lr:g}"]["fit_ce_seedmean"] <= best + TIE)
res["selected_lr"] = sel
g = res["lr"][f"{sel:g}"]["readouts"]["cosine_U"]
res["status"] = "above_floor" if g["gain_vs_freq_MRR10"]["L95"] > 0 else "floor_not_above_frequency"
res["near_w2v"] = g["MRR10_seedmean"] >= 0.118
(OUT / "lrgrid_u50_gpu.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
