"""Train + evaluate one arm/seed on WikiText-103 (prereg W2E_CORPUS_SCALE_PREREG sec 7). Resumable per epoch."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from word_energy.w2e import big, train as T, experiment as X, model as M, r0

EPOCHS, EPOCH_LEN = 10, 1_000_000
OUT = big.OUT
LR = {"B": 0.03, "sgns_u6": 0.01, "sgns_sb11": 0.003, "sgns_u50": 0.01, "sgns_u100": 0.01, "B_signed": 0.03}


def get_arrays():
    f = OUT / "arrays10M.npz"
    if not f.exists():
        arr, st = big.build_arrays(5_000_000)
        perm = np.random.default_rng(20261208).permutation(len(arr["train_pairs"]))
        arr["train_pairs"] = arr["train_pairs"][perm]
        np.savez(f, **arr); (OUT / "arrays10M_stats.json").write_text(json.dumps(st, indent=1))
    with np.load(f) as z:
        arr = {k: z[k] for k in z.files}
    arr["epoch_len"] = EPOCH_LEN
    return arr


def main(arm, seed, lr=None, tag=""):
    lr = LR[arm] if lr is None else float(lr); d = OUT / "runs" / f"{arm}_s{seed}_lr{lr:g}{tag}"; d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        print("done already"); return
    arr = get_arrays()
    if arm == "sgns_u100" or tag == "_gpu":  # parameters trained on Modal and downloaded; evaluate only
        p, meta = X.load_params(d / "params.npz")
        if (meta["arm"], meta["seed"], meta["lr"], meta["epochs"], meta["epoch_len"]) != (arm, seed, lr, EPOCHS, EPOCH_LEN):
            raise ValueError("downloaded parameters do not match requested run")
        hist, secs = meta["history"], meta["train_seconds"]
    else:
        p, hist, secs = T.train(arm, arr, seed, EPOCHS, lr, ckpt=d / "ckpt.npz")
        X.save_params(d / "params.npz", p, {"arm": arm, "seed": seed, "lr": lr, "epochs": EPOCHS, "epoch_len": EPOCH_LEN, "history": hist})
    t0 = time.perf_counter()
    vocab, idx, elig = big.load_panel()
    a_idx = np.array([idx[e["anchor"]] for e in elig]); gold = [set(idx[w] for w in e["gold_in_vocab"]) for e in elig]
    tab = big._tables(arm, p)
    res = {"arm": arm, "seed": seed, "lr": lr, "train_seconds_this_session": secs, "final_train_loss": hist[-1]["train_loss"], "readouts": {}}
    per = {}
    for name, S in big.similarity_readouts(arm, p, tab, a_idx).items():
        order = r0.rank_rows(S, a_idx)
        mrr, hit, rec = r0.metrics_from_order(order, gold)
        per[name] = np.stack([mrr, hit, rec])
        res["readouts"][name] = {"MRR10": float(mrr.mean()), "Hit10": float(hit.mean()), "Recall10": float(rec.mean())}
        res.setdefault("top10_first5", {})[name] = {elig[i]["anchor"]: [vocab[j] for j in order[i][:10]] for i in range(5)}
    np.savez(d / "synonym_metrics.npz", **per)
    rng = np.random.default_rng(20261208); dv = arr["dev_pairs"]; sub = dv[rng.choice(len(dv), 6000, replace=False)]
    ce = big.pair_ce(arm, p, tab, np.log(arr["f_pair"]), sub)
    fit, rep = ce[:, :2000].mean(1), ce[:, 2000:].mean(1)
    k = int(np.argmin(fit))
    res["ce"] = {"T_grid": list(big.T_GRID), "fit_mean": fit.tolist(), "T_star": big.T_GRID[k], "report_ce_T_star": float(rep[k]), "report_ce_T1": float(rep[1]),
                 "unigram_report": float((-np.log(arr["f_pair"])[sub[2000:, 1]]).mean()), "n_fit": 2000, "n_report": 4000}
    res["eval_seconds"] = time.perf_counter() - t0; res["peak_rss_gib"] = X.peak_rss_gib()
    (d / "done.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "top10_first5"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None, sys.argv[4] if len(sys.argv) > 4 else "")  # optional LR override, "_gpu" tag (prereg sec 9)
