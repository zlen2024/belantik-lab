"""Idempotent logging of Word2Energy development runs to the local MLflow SQLite tracker."""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from word_energy.tracking import RunContract, log_contract, tracking_uri
from word_energy.w2e import data as wdata, experiment as X, model as M

EXPERIMENT = "word-energy-w2e"
ROOT = Path(__file__).resolve().parents[2]


def _find(client, exp_id, key):
    runs = client.search_runs([exp_id], filter_string=f"tags.w2e_key = '{key}' and attributes.status = 'FINISHED'", max_results=1)
    return runs[0].info.run_id if runs else None


def _contract(arm, seed, manifest, kind):
    spec = M.ARMS.get(arm)
    ising = spec is not None and spec.kind == "ising"
    return RunContract(
        execution_tier="classical", device_class="cpu_gpu_simulator",
        model_family=f"word2energy_{arm}" if arm else "word2energy_aggregate",
        energy_convention="U_w=-log q_w, q_w ∝ exp(L_w), dimensionless (beta absorbed, not joules); score S=logZ_pair-logZ_w-logZ_v" if ising else "dot-product logit (SGNS), no energy",
        variable_encoding="spin {-1,+1}" if ising else "real vectors",
        beta_temperature_convention="beta=1 absorbed; calibration temperature T fit on dev for CE only",
        sampler_schedule="none: exact transfer-matrix partition (train) and 2^K enumeration (eval); no Gibbs sampling",
        seed=seed, data_hash=manifest["hashes"].get("train_pairs", "n/a") + "|" + manifest["hashes"].get("dev_pairs", "n/a"),
        data_split="WikiText-2 train.parquet 450/150 article split seed 52010; official validation excluded; no blind final",
        graph_summary=(f"path K={spec.K}, per word {spec.K} fields + {spec.K - 1 if spec.learn_J else 0} J; pair graph = two paths + diagonal links" if ising else "n/a"),
        limitations="development record only; coverage 74%<90%; no licensed similarity; no blind split; classical CPU, not thermodynamic hardware",
    )


def log_all(arrays, manifest, out: Path, data_dir: Path):
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    sel = json.loads((out / "lr_selection.json").read_text())
    ids = {}
    runs = [(a, s, sel[a]["lr"]) for a in X.ARM_ORDER for s in X.SEEDS]
    runs += [(a, 17, lr) for a in X.ARM_ORDER for lr in X.LR_GRID if lr != sel[a]["lr"]]  # tuning runs (seed 17)
    for arm, seed, lr in runs:
        key = f"{arm}_s{seed}_lr{lr:g}"
        d = X.run_dir(out, arm, seed, lr)
        if not (d / "done.json").exists():
            continue
        found = _find(client, exp_id, key)
        if found:
            ids[key] = found
            continue
        s = json.loads((d / "done.json").read_text())
        with mlflow.start_run(run_name=key) as run:
            log_contract(mlflow, _contract(arm, seed, manifest, "arm"), {"arm": arm, "seed": seed, "lr": lr, "epochs": s["epochs"], "optimizer": "adam clip5 batch512", "R": 5})
            mlflow.set_tags({"w2e_key": key, "semcor_read": "false", "pw_eval_read": "false", "final_eval_opened": "false",
                             "role": "tuning" if lr != sel[arm]["lr"] else "selected", "prereg": "notes/W2E_PREREG_PHASE_AB.md"})
            mlflow.log_params({"arm": arm, "seed": seed, "lr": lr, "epochs": s["epochs"], "n_active_params": s["n_active_params"], "batch": 512, "R": 5})
            mlflow.log_metrics({"dev_ce_T": s["ce_T"], "dev_ce_T1": s["ce_T1"], "T_star": s["T"], "final_train_loss": s["final_train_loss"],
                                "train_seconds": s["train_seconds_this_session"], "eval_seconds": s["eval_seconds"], "peak_rss_gib": s["peak_rss_gib"]})
            for f in ("done.json", "params.npz", "ce_doc.npz"):
                mlflow.log_artifact(str(d / f), key)
            ids[key] = run.info.run_id
    agg_key = "aggregate_dev"
    if (out / "analysis.json").exists() and not _find(client, exp_id, agg_key):
        a = json.loads((out / "analysis.json").read_text())
        with mlflow.start_run(run_name=agg_key) as run:
            log_contract(mlflow, _contract(None, 17, manifest, "agg"), {"selection": sel, "arms": list(X.ARM_ORDER)})
            mlflow.set_tags({"w2e_key": agg_key, "semcor_read": "false", "pw_eval_read": "false", "final_eval_opened": "false",
                             "H1": a["H1"], "H1_ce_component": a["H1_ce_component"], "H2": a["H2"], "child_runs": json.dumps(ids)})
            mlflow.log_metrics({"unigram_ce": a["unigram_ce"], **{f"ce_T_{k}": v for k, v in a["ce_mean_T"].items()},
                                "min_detectable_ce_diff": a["min_detectable_ce_diff_80pct"]})
            for f in ("analysis.json", "lr_selection.json", "diagnostics.json", "bench.json"):
                if (out / f).exists():
                    mlflow.log_artifact(str(out / f))
            mlflow.log_artifact(str(data_dir / "manifest.json"), "data")
            for f in ("notes/W2E_PREREG_PHASE_AB.md", "theory/W2ECauchySchwarz.lean", "scripts/w2e_cli.py"):
                mlflow.log_artifact(str(ROOT / f), "source_snapshot")
            for f in (ROOT / "word_energy/w2e").glob("*.py"):
                mlflow.log_artifact(str(f), "source_snapshot/word_energy_w2e")
            print("aggregate run", run.info.run_id)
    print(json.dumps({"logged_or_found": len(ids)}))


def log_ab2(manifest, out: Path, data_dir: Path):
    """Idempotent A/B-2 logging (tag control_AB2 and prereg hash)."""
    import hashlib
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    prereg = ROOT / "notes/W2E_PREREG_PHASE_AB2.md"
    ph = hashlib.sha256(prereg.read_bytes()).hexdigest()
    sel = json.loads((out / "lr_selection_ab2.json").read_text())
    ids = {}
    for arm in M.AB2_ARMS:
        for seed, lr in [(s, sel[arm]["lr"]) for s in X.SEEDS] + [(17, l) for l in X.LR_GRID if l != sel[arm]["lr"]]:
            key = f"{arm}_s{seed}_lr{lr:g}"
            found = _find(client, exp_id, key)
            if found:
                ids[key] = found
                continue
            d = X.run_dir(out, arm, seed, lr)
            s = json.loads((d / "done.json").read_text())
            with mlflow.start_run(run_name=key) as run:
                log_contract(mlflow, _contract(arm, seed, manifest, "arm"), {"arm": arm, "seed": seed, "lr": lr, "epochs": s["epochs"], "prereg_sha256": ph})
                mlflow.set_tags({"w2e_key": key, "control_AB2": "true", "prereg_ab2_sha256": ph, "semcor_read": "false", "pw_eval_read": "false", "final_eval_opened": "false"})
                mlflow.log_params({"arm": arm, "seed": seed, "lr": lr, "epochs": s["epochs"], "n_active_params": s["n_active_params"]})
                mlflow.log_metrics({"dev_ce_T": s["ce_T"], "dev_ce_T1": s["ce_T1"], "T_star": s["T"], "train_seconds": s["train_seconds_this_session"], "peak_rss_gib": s["peak_rss_gib"]})
                for f in ("done.json", "params.npz", "ce_doc.npz"):
                    mlflow.log_artifact(str(d / f), key)
                ids[key] = run.info.run_id
    if not _find(client, exp_id, "aggregate_ab2"):
        a = json.loads((out / "ab2_analysis.json").read_text())
        with mlflow.start_run(run_name="aggregate_ab2") as run:
            log_contract(mlflow, _contract(None, 17, manifest, "agg"), {"selection": sel, "prereg_sha256": ph})
            mlflow.set_tags({"w2e_key": "aggregate_ab2", "control_AB2": "true", "prereg_ab2_sha256": ph, "child_runs": json.dumps(ids),
                             "delta1": a["diffs"]["delta1_sb11_minus_t11"]["label"], "delta2": a["diffs"]["delta2_Bsigned_minus_B"]["label"]})
            mlflow.log_metrics({f"ce_T_{k}": v for k, v in a["ce_mean_T"].items()} if "ce_mean_T" in a else {f"ce_T_{k}": v for k, v in a["ce_T"].items()})
            for f in ("ab2_analysis.json", "lr_selection_ab2.json"):
                mlflow.log_artifact(str(out / f))
            for f in ("notes/W2E_PREREG_PHASE_AB2.md", "tests/test_w2e_ab2.py", "word_energy/w2e/ab2.py", "word_energy/w2e/model.py"):
                mlflow.log_artifact(str(ROOT / f), "source_snapshot")
            print("aggregate_ab2", run.info.run_id)


def log_r0(manifest, r0_dir: Path):
    """Idempotent logging of the R0 audit (tag w2e_key=r0_audit)."""
    from word_energy.w2e import r0 as R
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    if _find(client, exp_id, "r0_audit"):
        print("r0 already logged")
        return
    res = json.loads((r0_dir / "r0_results.json").read_text())
    man = json.loads((r0_dir / "manifest.json").read_text())
    with mlflow.start_run(run_name="r0_audit") as run:
        log_contract(mlflow, _contract(None, 17, manifest, "agg"), {"protocol": "notes/W2E_R0_PREREG.md", "manifest": man, "panel_stats": res["panel_stats"]})
        mlflow.set_tags({"w2e_key": "r0_audit", "synonym_gate": res["synonym_gate"], "semcor_read": "false", "pw_eval_read": "false", "final_eval_opened": "false", "training": "none",
                         "manifest_sha256": R.sha(r0_dir / "manifest.json"), "panel_sha256": R.sha(r0_dir / "panel.json"), "prereg_sha256": R.sha(ROOT / "notes/W2E_R0_PREREG.md"),
                         "vocab_sha256": man["vocab_sha256"], "data_manifest_sha256": man["data_manifest_sha256"]})
        mlflow.log_metrics({"gold_coverage_orig": res["coverage_gold_orig"], "n_anchors": res["n_anchors"], **{f"syn_mrr10_{k.replace(':', '_')}": v["mean"]["mrr10"] for k, v in res["synonym"].items()}})
        for f in ("manifest.json", "panel.json", "r0_results.json", "demo.json", "anchor_rankings_seed17.json"):
            mlflow.log_artifact(str(r0_dir / f))
        for f in ("notes/W2E_R0_PREREG.md", "scripts/w2e_r0.py", "word_energy/w2e/r0.py", "tests/test_w2e_r0.py"):
            mlflow.log_artifact(str(ROOT / f), "source_snapshot")
        print("r0 run", run.info.run_id)
