import json, mlflow
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[2]; R = json.loads((H / "result.json").read_text()); ref = json.loads((H / "reference_manifest.json").read_text())
mlflow.set_tracking_uri("sqlite:///" + (P / "tracking/mlflow.db").as_posix()); mlflow.set_experiment("word2energy-sgns-scale")
with mlflow.start_run(run_name="meaning-v2-vocab5k") as run:
    mlflow.set_tags(dict(execution_tier="classical scoring of thrml_simulator embeddings", device_class="cpu_gpu_simulator", git_commit="6a1ad25", source_run="7f44a033be4d43a8820122306036c384", reference_sha256=ref["sha256"], limitations="cosine by CPU; controls 1 seed", note="notes/W2E_MEANING5K_RESULT.md")); mlflow.log_params(dict(V=5000, D=48, readouts="A centre+context centred; B centre", **{f"pairs_{k}": v for k, v in R["pairs"].items()}))
    for n, o in R["results"].items():
        for a, v in o["arms"].items(): mlflow.log_metric(f"{n}.{a}", v["rho"])
    for f in ("result.json", "PROTOCOL.md", "reference_manifest.json", "../../../notes/W2E_MEANING5K_RESULT.md"): mlflow.log_artifact(str(H / f))
    rid = run.info.run_id
s = json.loads((H.parent / "sgns_vocab5k_v1/model_record.json").read_text())
json.dump(dict(name="w2e-meaning-v2", status="completed", purpose="Do the 5,000-word spin-trained embeddings carry word similarity?", model="no training; embeddings of sgns_vocab5k_v1 (480,000 parameters, 1.92 MB)", weights_sha256=R["weights_sha256"], data=dict(reference=ref, human="MEN 899, SimLex-999 398, WordSim-353 178 covered pairs; licence for redistribution not verified, files not committed"), seeds=[0, 1, 2], command="python reference.py; python test_meaning.py (once)", environment=dict(python="3.13", hardware="local i5-1335U", cost_usd=0), results=dict(passed=R["passed"], verdict=R["verdict"], file="result.json"), links=dict(code_commit="6a1ad25", training_commit=s["links"]["code_commit"], mlflow_run_id=rid, huggingface=None), unknown=dict(huggingface="not uploaded")), open(H / "model_record.json", "w"), indent=1); print(rid)
