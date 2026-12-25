import hashlib, json, mlflow
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; R = json.loads((H / "test_result.json").read_text())
mlflow.set_tracking_uri("sqlite:///" + (P / "tracking/mlflow.db").as_posix()); mlflow.set_experiment("word2energy-sgns-scale")
with mlflow.start_run(run_name="strong-chain-v1-TEST2") as run:
    mlflow.set_tags(dict(execution_tier="thrml_simulator", device_class="cpu_gpu_simulator", backend="thrml 0.1.4, jax 0.12.0.1, custom conditional sampler + xoshiro128++", git_commit="1832379", hardware="Modal T4 (training), i5-1335U (scoring)", model_family="Ising EBM, W3 wheels in an open chain, K=1, per-hub error", encoding="{-1,+1}, beta=1, E=-(h.z)-sum J z z", graph="D=24 135/206/deg 8; D=48 271/414/deg 8", sampler="samples/burn-in: on 1024/32, off 512/32, free 512/256", data_sha256=json.loads((H / "test2_manifest.json").read_text())["sha256"], limitations="simulator; exact P(y) and host hub averaging at evaluation", note="notes/W2E_CHAIN_RESULT.md"))
    mlflow.log_params(dict(seeds="0,1,2", K="1 and 0", J=1., positives=599808, batch=256))
    for k, v in R["arms"].items(): mlflow.log_metric("gain." + k, v["gain"])
    for k, v in R["results"].items(): mlflow.log_metric(k.replace("/", "_over_"), v.get("ratio", v.get("diff")))
    for k, v in R["passed"].items(): mlflow.log_metric("pass." + k.replace("/", "_over_"), float(v))
    for f in ("test_result.json", "old_dev_scores.json", "graph.json", "graph_before.png", "graph_after.png", "PROTOCOL.md", "test2_manifest.json", "../../../notes/W2E_CHAIN_RESULT.md"): mlflow.log_artifact(str(H / f))
    rid = run.info.run_id
m = json.loads((H / "model_record.json").read_text()); m.update(status="completed", purpose="Can wheels share evidence through the spin chain alone (K=1, no host averaging of hubs in training) when trained from THRML samples?", results=dict(evaluation_command="python test_final.py (once)", passed=R["passed"], **R["results"], limitations=["simulator", "host averages hubs at evaluation", "exact P(y) for gate scores", "sampled lr from two points"]))
m["model"]["parameters_total"] = {"D24": 48000, "D48": 96000}; m["model"]["weights_mb_expected"] = {"D24": .192, "D48": .384}; m["model"]["graph"]["D48"] = dict(spins=271, edges=414, degree=[2, 3.06, 8]); m["data"]["evaluation"] = "TEST-2, 200 unseen WikiText-103 articles (test2_manifest.json); lr on old v1 DEV"
m["environment"].update(cost_usd_estimated=1.8, cost_usd_actual=None); lock = json.loads((H / "test_opened.lock").read_text()); m["links"] = dict(code_commit="1832379", mlflow_run_id=rid, graph_figure_before="graph_before.png", graph_figure_after="graph_after.png", checkpoint_path="runs/many/ (local)", checkpoint_sha256={Path(k).name: v for k, v in lock.items() if "sampled" in k}, huggingface=None)
m["unknown"] = dict(cost_usd_actual="workspace credits cover the bill so far"); (H / "model_record.json").write_text(json.dumps(m, indent=1)); print(rid)
