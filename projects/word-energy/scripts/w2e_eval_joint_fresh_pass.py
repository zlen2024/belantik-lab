"""Score the frozen fresh-pass comparison locally."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,objective_alignment as O,joint_fresh_pass as F
from word_energy.tracking import RunContract,tracking_uri,log_contract,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/"experiments/w2e/joint_fresh_pass_v1"
BASE=ROOT/"experiments/w2e/corpus103"
OLD=ROOT/"experiments/w2e/objective_alignment_v1"

def main():
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    baseline=json.loads((OLD/"evaluation.json").read_text())["metrics"]["A0"]
    ref=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    w2v=np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
    manifest=json.loads((DIR/"manifest.json").read_text())
    metrics={};vectors={}
    for arm in ("F0","F1"):
        info=json.loads((DIR/arm/"done.json").read_text())
        ranks=json.loads((DIR/arm/"rankings.json").read_text())
        if (ranks["anchors"]!=anchors or ranks["arm"]!=arm or ranks["checkpoint_sha256"]!=info["checkpoint_sha256"]
            or info["initial_sha256"]!=O.A0_SHA or info["pairs"]!=F.N or info["pair_manifest_sha256"]!=manifest["pairs_sha256"]):
            raise RuntimeError("Run/ranking identity mismatch")
        metrics[arm]={};vectors[arm]={}
        for name in ("joint","visible"):
            order=np.asarray(ranks[name],dtype=int)
            if (order.shape!=(len(anchors),10) or (order<0).any() or (order>=150000).any()
                or (order==np.array(anchors)[:,None]).any() or any(len(set(r))!=10 for r in order)):
                raise RuntimeError("Invalid rankings")
            mrr,hit,recall=r0.metrics_from_order(order,gold)
            old=np.array([baseline[name]["mrr_by_anchor"][p["anchor"]] for p in panel])
            metrics[arm][name]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"hit_count":int(hit.sum()),
               "Recall10":float(recall.mean()),"vs_A0":ci(mrr-old,clusters),"vs_word2vec":ci(mrr-w2v,clusters),
               "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
            vectors[arm][name]=mrr
            print(arm,name,json.dumps({k:v for k,v in metrics[arm][name].items() if k!="mrr_by_anchor"}),flush=True)
    result={"metrics":metrics,"F1_vs_F0":{name:ci(vectors["F1"][name]-vectors["F0"][name],clusters) for name in ("joint","visible")},
        "development_win":[arm for arm in metrics if metrics[arm]["joint"]["MRR10"]>ref["MRR10"] and metrics[arm]["joint"]["hit_count"]>=20],
        "advance":[arm for arm in metrics if metrics[arm]["joint"]["MRR10"]>=baseline["joint"]["MRR10"]+.01 and metrics[arm]["joint"]["hit_count"]>=baseline["joint"]["hit_count"]],
        "scope":"single-seed development exact continuation"}
    path=DIR/"evaluation.json";path.write_text(json.dumps(result,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_joint_fresh_pass_seed1811") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="remote_simulator",
            model_family="word2energy_selector128",energy_convention="signed score or joint log BC",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
            sampler_schedule="exact SGD, fixed matched 5 negatives",seed=F.SEED,data_hash=manifest["source_sha256"],
            data_split="WT103 train-only fresh full pass; frozen WordNet development",
            graph_summary="149-spin or paired 298-spin, sparse two-colour",
            limitations="one seed, reused development panel, exact training only"),{"manifest":manifest,
             "trainer_sha256":sha256_file(ROOT/"word_energy/w2e/joint_fresh_pass.py"),
             "protocol_sha256":sha256_file(ROOT/"notes/W2E_JOINT_FRESH_PASS_PROTOCOL.md")})
        for arm,readouts in metrics.items():
            for name,row in readouts.items():
                mlflow.log_metrics({f"{arm}_{name}_{k}":row[k] for k in ("MRR10","hit_count","Recall10")})
        for file in (path,DIR/"manifest.json",ROOT/"notes/W2E_JOINT_FRESH_PASS_PROTOCOL.md"):mlflow.log_artifact(str(file))
        for arm in ("F0","F1"):mlflow.log_artifact(str(DIR/arm/"done.json"),arm)
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
