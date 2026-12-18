"""Stage the approved train split and evaluate downloaded spin fields locally."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e import big, r0


def stage():
    target = big.OUT / "w2e_scale_train.npz"
    with np.load(big.OUT / "tokens.npz", allow_pickle=False) as data:
        ids = data["ids"][~data["dev_token"]]
    count = np.bincount(ids[ids >= 0], minlength=150_000)
    pending = target.with_suffix(".tmp.npz")
    np.savez_compressed(pending, ids=ids, count=count)
    pending.replace(target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps({"file": str(target), "in_vocab_train_tokens": int(count.sum()), "sha256": digest}))


def evaluate(path):
    with np.load(path, allow_pickle=False) as saved:
        h, history = saved["fields"], json.loads(str(saved["history"]))
    vocab, idx, panel = big.load_panel()
    anchors = np.array([idx[p["anchor"]] for p in panel])
    gold = [set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    if h.shape[1] > 128:
        from word_energy.w2e.scale_selector import similarity
        scores = similarity(h, anchors)
    else:
        logcosh = lambda x: np.logaddexp(x, -x) - np.log(2)
        marg = logcosh(h).sum(axis=1) * .5
        scores = np.empty((len(anchors), len(vocab)), dtype=np.float32)
        for i, a in enumerate(anchors):
            for lo in range(0, len(vocab), 8192):
                sl = slice(lo, lo + 8192)
                scores[i, sl] = logcosh((h[a] + h[sl]) * .5).sum(axis=1) - marg[a] - marg[sl]
    mrr, hit, recall = r0.metrics_from_order(r0.rank_rows(scores, anchors), gold)
    ref = json.loads((big.OUT / "word2vec300_standard/done.json").read_text())
    ref_mrr = np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
    result = {"MRR10": float(mrr.mean()), "Hit10": float(hit.mean()), "Recall10": float(recall.mean()),
              "history": history, "pairs_processed": sum(row["pairs"] for row in history),
              "word2vec300_MRR10": ref["MRR10"], "gap": r0.cluster_bootstrap(mrr - ref_mrr, r0.clusters(panel)),
              "mrr_by_anchor": {p["anchor"]: float(mrr[i]) for i, p in enumerate(panel)}}
    if h.shape[1] > 128:
        baseline = json.loads((big.OUT / "j0_128_s17_295ca5d31b73/result.json").read_text())
        base_mrr = np.array([baseline["mrr_by_anchor"][p["anchor"]] for p in panel])
        baseline_history = [row["pairs"] for row in baseline["history"]]
        if [row["pairs"] for row in history] != baseline_history:
            raise ValueError("Selector exposure does not match the frozen independent-spin run")
        result.update(j0_128_MRR10=baseline["MRR10"],
                      gap_vs_j0=r0.cluster_bootstrap(mrr - base_mrr, r0.clusters(panel)))
    (path.parent / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "mrr_by_anchor"}, indent=2))
    return result


def log_result(path, result):
    import mlflow
    from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

    info = json.loads((path.parent / "done.json").read_text())
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("word-energy-w2e")
    selector = info["arm"] == "selector_128_signed"
    key = f"{'selector' if selector else 'j0'}_128_scale_{info['data_sha256'][:12]}"
    old = mlflow.search_runs(filter_string=f"tags.w2e_key = '{key}' and attributes.status = 'FINISHED'", max_results=1)
    if not old.empty:
        print(f"MLflow {old.iloc[0]['run_id']}")
        return
    cfg = {"gpu": info["device"], "remote_jax": info["jax"], "optimizer": "sparse SGD",
           "passes": len(info["history"]), "spins": 128, "pairs": result["pairs_processed"],
           "trainer_sha256": sha256_file(ROOT / "word_energy/w2e/scale_independent.py")}
    with mlflow.start_run(run_name=key) as active:
        log_contract(mlflow, RunContract(
            execution_tier="classical", device_class="remote_simulator", model_family=f"word2energy_{info['arm']}",
            energy_convention="dimensionless log partition ratio, with constant removed",
            variable_encoding="spin {-1,+1}", beta_temperature_convention="beta absorbed",
            sampler_schedule="fixed-noise contrast, exact block partition" if selector else "fixed-noise contrast, exact independent-spin partition",
            seed=17, data_hash=info["data_sha256"], data_split="WT103 train articles; WordNet dev",
            graph_summary="21 six-leaf selectors and two independent spins per word" if selector else "128 independent spins per word, diagonal signed pair coupling",
            limitations="single seed; exposure and architecture differ from Word2Vec 300",
        ), cfg)
        mlflow.set_tag("w2e_key", key)
        mlflow.log_metrics({k: result[k] for k in ("MRR10", "Hit10", "Recall10", "word2vec300_MRR10")})
        mlflow.log_metrics({f"gap_{k}": v for k, v in result["gap"].items()})
        if selector:
            mlflow.log_metrics({"j0_128_MRR10": result["j0_128_MRR10"],
                                **{f"gap_vs_j0_{k}": v for k, v in result["gap_vs_j0"].items()}})
        mlflow.log_artifact(str(path.parent / "result.json"))
        mlflow.log_artifact(str(path.parent / "done.json"))
        print(f"MLflow {active.info.run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--log", action="store_true", help="Log evaluated metrics to local MLflow")
    args = parser.parse_args()
    if args.evaluate is None:
        stage()
    else:
        result = evaluate(args.evaluate)
        if args.log:
            log_result(args.evaluate, result)
