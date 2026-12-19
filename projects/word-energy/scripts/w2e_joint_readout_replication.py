"""Evaluate one frozen readout on two stored checkpoints, with no weight updates."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,objective_alignment as O,plan_a
from word_energy.tracking import tracking_uri,log_contract,RunContract,sha256_file
from w2e_eval_plan_a import ci
BASE=ROOT/"experiments/w2e/corpus103"
DIR=ROOT/"experiments/w2e/objective_alignment_v1"

def main():
    _,idx,panel=big.load_panel()
    anchors=np.asarray([idx[p["anchor"]] for p in panel])
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    cl=r0.clusters(panel)
    ref=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    w2v=np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
    paths={"v1":(BASE/"runs/selector_128_s17_295ca5d31b73/fields.npz",BASE/"runs/selector_128_s17_295ca5d31b73/result.json","1a2572a94c0c46dcfbf5b4ec260298e0ffe0d467f4d87457ee3b7c65110fefb5"),
           "s1":(BASE/"thrml_rb_s1803_u2048/hybrid.npz",BASE/"thrml_rb_s1803_u2048/evaluation.json","5624e29135064d947ec3d8520ea91cc1263ecccd8132fc1f955269e9930fee36")}
    result={}
    for name,(checkpoint,metrics,digest) in paths.items():
        if sha256_file(checkpoint)!=digest:raise RuntimeError("Checkpoint hash mismatch")
        old=json.loads(metrics.read_text())
        if name=="s1":old=old["hybrid"]
        prev=np.array([old["mrr_by_anchor"][p["anchor"]] for p in panel])
        with np.load(checkpoint,allow_pickle=False) as f:
            scores=O.joint_similarity(f["fields"],anchors)
        order=r0.rank_rows(scores,anchors)
        mrr,hit,recall=r0.metrics_from_order(order,gold)
        result[name]={"MRR10":float(mrr.mean()),"hit_count":int(hit.sum()),"Recall10":float(recall.mean()),
            "visible_MRR10":float(prev.mean()),"visible_hit_count":int((prev>0).sum()),
            "vs_visible":ci(mrr-prev,cl),"vs_word2vec":ci(mrr-w2v,cl),
            "checkpoint_sha256":digest,
            "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
        print(name,json.dumps({k:v for k,v in result[name].items() if k!="mrr_by_anchor"}),flush=True)
    result["replicated"]=all(v["MRR10"]>v["visible_MRR10"] and v["hit_count"]>=v["visible_hit_count"] for v in result.values())
    target=DIR/"joint_replication.json";target.write_text(json.dumps(result,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_joint_readout_replication") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="cpu_gpu_simulator",
            model_family="word2energy_selector_128",energy_convention="joint log BC exact",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
            sampler_schedule="exact readout, no training",seed=1807,data_hash=O.PASS_SHA,
            data_split="historical WordNet development fixed panel",graph_summary="149-spin stars",
            limitations="related checkpoints; one development panel; classical readout of exact and THRML-trained weights"),
            {"checkpoints":{k:v[2] for k,v in paths.items()}})
        for k in paths:
            mlflow.log_metrics({f"{k}_{m}":result[k][m] for m in ("MRR10","hit_count","Recall10")})
        mlflow.log_artifact(str(target));mlflow.log_artifact(str(ROOT/"notes/W2E_JOINT_READOUT_REPLICATION.md"))
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
