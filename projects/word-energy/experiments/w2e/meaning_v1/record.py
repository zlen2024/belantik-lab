import json, mlflow
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; R = json.loads((H / "result.json").read_text())
mlflow.set_tracking_uri("sqlite:///" + (P / "tracking/mlflow.db").as_posix()); mlflow.set_experiment("word2energy-sgns-scale")
with mlflow.start_run(run_name="meaning-v1") as run:
    mlflow.set_tags(dict(execution_tier="classical_reference (evaluation of THRML-simulator-trained embeddings)", device_class="cpu_gpu_simulator", git_commit="8d14ab2", encoding="cosine of centre vectors", data_sha256=json.loads((H / "reference_manifest.json").read_text())["sha256"], limitations="usage similarity, not synonymy; win over Word2Vec depends on readout", note="notes/W2E_MEANING_RESULT.md"))
    for n in ("usage", "men"):
        for k, v in R["results"][n]["arms"].items(): mlflow.log_metric(f"{n}.{k}", v["rho"])
    for k, v in R["passed"].items(): mlflow.log_metric("pass." + k, float(v)) if isinstance(v, bool) else mlflow.set_tag(k, v)
    for f in ("PROTOCOL.md", "result.json", "reference_manifest.json", "diag_readout.json", "diag_w2v_lr.json", "model_record.json", "../../../notes/W2E_MEANING_RESULT.md"): mlflow.log_artifact(str(H / f))
    (H / "mlflow_run.txt").write_text(run.info.run_id); print(run.info.run_id)
