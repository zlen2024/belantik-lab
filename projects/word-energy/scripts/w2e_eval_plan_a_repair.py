"""The one frozen Plan A readout repair, no optimization."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,plan_a
from word_energy.tracking import tracking_uri,log_contract,RunContract,sha256_file
from w2e_eval_plan_a import ci

DIR=ROOT/"experiments/w2e/plan_a_v1/seed17"
BASE=ROOT/"experiments/w2e/corpus103"

def main():
    checkpoint=DIR/"A1/final.npz"
    metadata=json.loads((DIR/"A1/done.json").read_text())
    expected=next(x["sha256"] for x in metadata["checkpoints"] if x["name"]=="final")
    if plan_a.sha(checkpoint)!=expected:
        raise RuntimeError("A1 final SHA mismatch")
    old=json.loads((DIR/"evaluation.json").read_text())
    vocab,idx,panel=big.load_panel();anchors=np.array([idx[p["anchor"]] for p in panel])
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    with np.load(checkpoint,allow_pickle=False) as f:
        q=f["fields"];k=f["context_fields"]
    q_scores=plan_a.similarity(q,anchors,128)
    q_order=r0.rank_rows(q_scores,anchors)[:,:10]
    remote=np.asarray(json.loads((DIR/"A1/rankings.json").read_text())["rankings"]["final"]["top10"])
    parity=int(np.all(q_order==remote,axis=1).sum())
    q_scores+=plan_a.similarity(k,anchors,128)
    q_scores*=.5
    order=r0.rank_rows(q_scores,anchors)
    mrr,hit,recall=r0.metrics_from_order(order,gold)
    references={"A0":old["A0"]["final"],"A1_Q":old["A1"]["final"],
                "word2vec":json.loads((BASE/"word2vec300_standard/done.json").read_text())}
    comparisons={}
    for name,ref in references.items():
        other=np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
        comparisons[name]=ci(mrr-other,clusters)
    result={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"hit_count":int(hit.sum()),"Recall10":float(recall.mean()),
            "comparison":comparisons,"checkpoint_sha256":expected,
            "Q_only_top10_exact_matching_anchors":parity,"total_anchors":len(anchors),
            "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr))),
            "top10":order[:,:10].tolist()}
    result["advance"]=result["MRR10"]>old["A0"]["final"]["MRR10"] or result["hit_count"]>old["A0"]["final"]["hit_count"]
    target=DIR/"repair.json";target.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ("top10","mrr_by_anchor")}),flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_plan_a_A1_equal_QK_readout_seed17") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="cpu_gpu_simulator",
            model_family="word2energy_plan_a_A1",energy_convention="two intrinsic role log-Bhattacharyya affinities averaged",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
            sampler_schedule="exact marginal evaluation, no training",seed=17,data_hash=plan_a.TRAIN_SHA,
            data_split="fixed WordNet development, untied seed17 checkpoint",
            graph_summary="two 298-spin pair graphs per two-role diagnostic",
            limitations="single fixed repair on repeatedly examined development panel; no training or hardware"),
            {"checkpoint_sha256":expected,"protocol_sha256":sha256_file(ROOT/"notes/W2E_PLAN_A_REPAIR.md")})
        mlflow.log_metrics({k:result[k] for k in ("MRR10","Hit10","hit_count","Recall10")})
        for artifact in (target,ROOT/"notes/W2E_PLAN_A_REPAIR.md"):
            mlflow.log_artifact(str(artifact))
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":
    main()
