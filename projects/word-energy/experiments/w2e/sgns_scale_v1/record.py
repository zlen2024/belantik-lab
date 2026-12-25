"""Finish model_record.json and log the study to the local MLflow store (python record.py, from this folder)."""
import hashlib, json, subprocess, sys
from pathlib import Path
import mlflow
H = Path(__file__).resolve().parent; P = H.parents[2]; R = json.loads((H / "test_result.json").read_text()); ch = json.loads((H / "lr_choice.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); commit = "497999d"
mlflow.set_tracking_uri("sqlite:///" + (P / "tracking/mlflow.db").as_posix()); mlflow.set_experiment("word2energy-sgns-scale")
with mlflow.start_run(run_name="chain-of-wheels-v2c-TEST") as run:
    mlflow.set_tags(dict(execution_tier="thrml_simulator", device_class="cpu_gpu_simulator", backend="thrml 0.1.4, jax 0.12.0.1, custom conditional sampler + xoshiro128++", hardware="Modal T4 (training), i5-1335U (scoring)", git_commit=commit, model_family="Ising EBM chain of wheels vs Word2Vec",
        encoding="{-1,+1}, beta=1, E=-(h.z)-sum J z z", sampler="two-colour block Gibbs, 3 chains per pair, on 1024/32, off 512/32, free 128/64 (samples/burn-in)", graph="D=8 44 spins 67 edges deg 9; D=32 182/277/10; D=64 366/557/10", data_sha256=R["sha256"]["runs/data.npz"], split="FIT 190 WikiText-2 articles; DEV 50, TEST 200 WikiText-103 articles",
        limitations="simulator; exact P-bar for scoring; host averages hub errors; chain not shown to help sampled training", note="notes/W2E_SCALE_RESULT.md"))
    mlflow.log_params({"seeds": "0,1,2", "K": .5, "J": 1., "positives": 599808, "batch": 256, **{f"lr.{k}": v for k, v in R["lr"].items()}})
    for k, v in R["arms"].items(): mlflow.log_metric("gain." + k.replace("|", "."), v["gain"])
    for g in ("G6", "G8"):
        for d, v in R[g].items(): mlflow.log_metric(f"{g}.{d}.ratio", v["ratio"])
    mlflow.log_metric("G7.ratio", R["G7"]["ratio"]); mlflow.log_metric("G9.exact.diff", R["G9"]["diff"]); mlflow.log_metric("G9.sampled.diff", R["G9_sampled"]["diff"])
    for k, v in R["passed"].items(): mlflow.log_metric("pass." + k, float(v))
    for f in ("test_result.json", "lr_choice.json", "graph.json", "graph_before.png", "graph_after.png", "check_final.jsonl", "hub_score.json", "data_manifest.json", "../../../notes/W2E_SCALE_RESULT.md", "../../../notes/W2E_SCALE_PROTOCOL.md", "../../../notes/W2E_SCALE_CRITIC3.md"): mlflow.log_artifact(str(H / f))
    rid = run.info.run_id
p = H / "model_record.json"; m = json.loads(p.read_text(encoding="utf8")); m["status"] = "completed"; m["training"]["learning_rate"] = {k: v for k, v in R["lr"].items() if "shuf" not in k and "J0" not in k}
files = {f: h for f, h in R["sha256"].items() if "/sampled_D" in f and "J1.0_lr" in f and "K0.5" in f}
m["model"]["checkpoint_mb_actual"] = {f: round((H / f).stat().st_size / 1e6, 3) for f in files}; m["links"].update(code_commit=commit, mlflow_run_id=rid, graph_figure_after="graph_after.png", checkpoint_path="runs/many/ (local; several seeds and lrs per file)", checkpoint_sha256=files)
m["environment"].update(cost_usd_estimated=2.4, cost_usd_actual=0.0, duration_s="D=8 3 min per seed batch, D=32 9 min, D=64 18 min on one T4")
m["results"].update(evaluation_command="python test_final.py (once)", metrics=[dict(name=k, **{a: b for a, b in R[g].items()}) if g == "G7" else dict(name=k, **R[g]) for k, g in (("sampled/exact D=8 TEST-A", "G7"), ("chain on - off, sampled D=32 TEST-B", "G9_sampled"))] + [dict(name=f"sampled/exact {d} TEST-B", **v) for d, v in R["G8"].items()] + [dict(name=k, **v) for k, v in R["sampled_over_w2v"].items()],
    verdict="Sampled training passes G7 and G8; G9 with samples fails, so the claim of one connected graph is dropped for this version")
m["results"]["limitations"] += ["gates use exact P-bar; with 128 hub samples the gain nearly halves", "the chain between wheels is not shown to help sampled training", "absolute gain is small for all models (AUC about .55-.56)", "word similarity not tested"]
for k in ("code_commit", "learning_rate"): m["unknown"].pop(k, None)
m["unknown"]["cost_usd_actual"] = "billed cost 0 so far because workspace credits cover it"
p.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf8"); print(rid)
