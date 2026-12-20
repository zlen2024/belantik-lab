"""Local gold evaluation of the frozen standalone student and teacher controls."""
import json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/"experiments/w2e/joint_distill_v1"
BASE=ROOT/"experiments/w2e/corpus103"
OLD=ROOT/"experiments/w2e/objective_alignment_v1"

def main():
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    cl=r0.clusters(panel)
    m=json.loads((DIR/"manifest.json").read_text());d=json.loads((DIR/"done.json").read_text())
    s=json.loads((DIR/"student_rankings.json").read_text());t=json.loads((DIR/"teacher_rankings.json").read_text())
    if s["anchors"]!=anchors or t["anchors"]!=anchors or s["checkpoint_sha256"]!=d["checkpoint_sha256"] or d["lists_sha256"]!=m["lists_sha256"]:
        raise RuntimeError("Evaluation identity mismatch")
    historical_w=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    historical_a=json.loads((OLD/"evaluation.json").read_text())["metrics"]["A0"]["joint"]
    historical_mrr=np.array([historical_w["mrr_by_anchor"][p["anchor"]] for p in panel])
    metrics={};vectors={}
    for name,rank in (("student",s["student"]),("student_visible",s["visible"]),
                      ("A0",t["A0"]),("word2vec",t["word2vec"]),("mixture",t["mixture"])):
        order=np.asarray(rank,dtype=int)
        if (order.shape!=(len(anchors),10) or (order<0).any() or (order>=150000).any()
                or (order==np.asarray(anchors)[:,None]).any() or any(len(set(x))!=10 for x in order)):
            raise RuntimeError("Invalid ranking")
        mrr,hit,recall=r0.metrics_from_order(order,gold)
        metrics[name]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"hit_count":int(hit.sum()),
                       "Recall10":float(recall.mean()),"mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
        vectors[name]=mrr
        print(name,metrics[name]["MRR10"],metrics[name]["hit_count"],flush=True)
    parity={"word2vec_exact_mrr":int(np.sum(vectors["word2vec"]==historical_mrr)),
            "A0_exact_mrr":int(np.sum(vectors["A0"]==np.array([historical_a["mrr_by_anchor"][p["anchor"]] for p in panel])))}
    comparisons={k:ci(vectors["student"]-vectors[k],cl) for k in ("A0","word2vec","mixture")}
    comparisons["historical_word2vec"]=ci(vectors["student"]-historical_mrr,cl)
    result={"metrics":metrics,"student_delta":comparisons,"baseline_parity":parity,
            "development_win":metrics["student"]["MRR10"]>historical_w["MRR10"] and metrics["student"]["hit_count"]>=20,
            "claim":"teacher-assisted standalone energy inference, historical development panel"}
    path=DIR/"evaluation.json";path.write_text(json.dumps(result,indent=2))
    print("GATE",result["development_win"],json.dumps(comparisons),flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_joint_distill_D1_seed1814") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="remote_simulator",
            model_family="word2energy_selector128_distilled",energy_convention="joint log BC listwise KL",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1; listwise calibration T separate",
            sampler_schedule="exact SGD teacher transfer; standalone exact raw joint inference",seed=1814,data_hash=m["lists_sha256"],
            data_split="WT103 train-only teachers; historical WordNet development",
            graph_summary="149-spin Ising word graph, two colours, 21 independent stars",
            limitations="teacher-assisted training, one seed, reused development panel; no Z1 run"),
            {"manifest":m,"student":d,"trainer_sha256":sha256_file(ROOT/"word_energy/w2e/joint_distill.py"),
             "protocol_sha256":sha256_file(ROOT/"notes/W2E_JOINT_DISTILL_PROTOCOL.md")})
        for name,row in metrics.items():
            mlflow.log_metrics({f"{name}_{k}":row[k] for k in ("MRR10","hit_count","Recall10")})
        for file in (path,DIR/"manifest.json",DIR/"done.json",ROOT/"notes/W2E_JOINT_DISTILL_PROTOCOL.md"):mlflow.log_artifact(str(file))
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
