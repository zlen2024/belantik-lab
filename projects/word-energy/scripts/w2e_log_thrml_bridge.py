"""Log the THRML bridge artifacts to the existing project tracker."""
import json
import sys

import mlflow
import numpy as np

from w2e_thrml_bridge import ROOT, RESULT
from w2e_thrml_pilot import PILOT, PATCH
from word_energy.tracking import RunContract, log_contract, tracking_uri, sha256_file


def log(path, metrics, protocol, limitations, extra_artifacts=()):
    data = json.loads(path.read_text())
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("word-energy-w2e")
    digest = sha256_file(path)
    key = f"{path.stem}_{digest[:12]}"
    found = mlflow.search_runs(filter_string=f"tags.w2e_key = '{key}' and attributes.status = 'FINISHED'",
                               max_results=1)
    if not found.empty:
        print(found.iloc[0]["run_id"])
        return
    with mlflow.start_run(run_name=path.stem) as active:
        contract = RunContract(
            execution_tier="thrml_simulator", device_class="cpu_gpu_simulator",
            model_family="word2energy_selector_128",
            energy_convention="E = -sum(b*s)-sum(J*s*s); score = log Z_pair - log Z_independent - constant",
            variable_encoding="{-1,+1}; bool True = +1", beta_temperature_convention="beta=1",
            sampler_schedule="two-colour Gibbs, independent random init, pair and cross-zero graphs",
            seed=data["seed"], data_hash=data["train_sha256"], data_split="WT103 train-only, first million tokens",
            graph_summary="298 spins, 380 edges, max degree 6, two colours", limitations=limitations,
            chain_count=data["chains"], burn_in=data["warmup"], sample_count=data["samples"])
        cfg = {"checkpoint_sha256": data["checkpoint_sha256"], "protocol_sha256": sha256_file(protocol),
               "bridge_source_sha256": sha256_file(ROOT / "scripts/w2e_thrml_bridge.py"),
               "pilot_source_sha256": sha256_file(ROOT / "scripts/w2e_thrml_pilot.py"), "device": "local CPU"}
        log_contract(mlflow, contract, cfg)
        mlflow.set_tags({"w2e_key": key, "verdict": data["verdict"]})
        mlflow.log_metrics(metrics(data))
        for artifact in (path, protocol, ROOT / "scripts/w2e_thrml_bridge.py",
                         ROOT / "scripts/w2e_thrml_pilot.py", *extra_artifacts):
            mlflow.log_artifact(str(artifact))
        print(active.info.run_id)


if __name__ == "__main__":
    protocol = ROOT / "notes/W2E_THRML_BRIDGE_PROTOCOL.md"
    log(RESULT, lambda d: {"max_gradient_rmse": max(p["rmse"] for p in d["pairs"]),
                           "max_gradient_error": max(p["max_error"] for p in d["pairs"]),
                           "pass_count": sum(p["passed"] for p in d["pairs"]), "seconds": d["seconds"]},
        protocol, "Three pairs from one center; gradient parity diagnostic; no semantic or physical-chip measurement")
    if PILOT.exists():
        log(PILOT, lambda d: {"updates": d["updates"], "scored_pairs": d["scored_pairs"],
                              "max_gradient_relative_error": max(p["gradient_relative_error"] for p in d["records"]),
                              "final_trajectory_relative_error": d["records"][-1]["trajectory_relative_error"],
                              "seconds": d["seconds"]}, protocol,
            "Four single-example updates; exact host logits; no new semantic score",
            (PATCH,))
