import json, mlflow; from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; R = json.loads((H / "result.json").read_text()); L = json.loads((H / "opened.lock").read_text()); g = json.loads((H / "graph.json").read_text())
mlflow.set_tracking_uri("sqlite:///" + (P / "tracking/mlflow.db").as_posix()); mlflow.set_experiment("word2energy-sgns-scale")
with mlflow.start_run(run_name="spin-read-v1") as run:
    mlflow.set_tags(dict(execution_tier="thrml_simulator", device_class="cpu_gpu_simulator", backend="thrml 0.1.4, custom conditional sampler and RNG", git_commit="7ad57a0", source_run="7f44a033be4d43a8820122306036c384", encoding="spin {-1,+1}, dimensionless", limitations="host saving needs on-chip counters (unknown); hubs idle", note="notes/W2E_SPIN_READ_RESULT.md"))
    mlflow.log_params(dict(V=5000, D=48, warmup=16, sweeps=1024, shortlist_sweeps=256, rerank_sweeps=8192, chains_per_pair=1, active_spins=240, active_edges=288, max_degree=g["degree"][2], seeds="0,1,2", test_title_sha=R["title_sha"]))
    for k in ("R1", "R2", "R3"):
        for a, v in R[k].items():
            if isinstance(v, float): mlflow.log_metric(f"{k}.{a}", v)
    mlflow.log_metric("spin_over_w2v", R["spin_over_w2v"]["ratio"]); mlflow.log_metric("control_gain", R["control"])
    for f in ("result.json", "PROTOCOL.md", "graph.json", "graph_read.png", "../../../notes/W2E_SPIN_READ_RESULT.md"): mlflow.log_artifact(str(H / f))
    rid = run.info.run_id
json.dump(dict(name="w2e-spin-read-v1", status="completed", purpose="Replace the host's score and cosine formulas with spin counts", model="no training; embeddings of sgns_vocab5k_v1 (480,000 parameters, 1.92 MB)", file_sha256=L, data=dict(test="last 300 titles of the hash-ordered TRAIN list, WikiText-103, never trained on", title_sha256=R["title_sha"], human="MEN 899 covered pairs, not committed"), seeds=[0, 1, 2], command="python test_read.py (once)", environment=dict(python="3.13", hardware="local i5-1335U", cost_usd=0), results=dict(passed=R["passed"], file="result.json"), links=dict(code_commit="7ad57a0", training_commit="afbdf43", mlflow_run_id=rid, huggingface=None), unknown=dict(huggingface="not uploaded", duration="per-seed time only in runs/test.log")), open(H / "model_record.json", "w"), indent=1); print(rid)
