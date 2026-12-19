"""Local gold-only evaluation of objective-alignment pilot."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,objective_alignment as O
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci

DIR=ROOT/"experiments/w2e/objective_alignment_v1"
BASE=ROOT/"experiments/w2e/corpus103"

def main():
    import mlflow
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    w2v=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    reference=np.array([w2v["mrr_by_anchor"][p["anchor"]] for p in panel])
    manifest=json.loads((DIR/"manifest.json").read_text())
    metrics={};vectors={}
    for arm in ("A0","O0","O1","O2"):
        ranks=json.loads((DIR/arm/"rankings.json").read_text())
        info=json.loads((DIR/arm/"done.json").read_text()) if arm!="A0" else None
        if ranks["anchors"]!=anchors or ranks["arm"]!=arm:raise RuntimeError("Ranking identity mismatch")
        expected=O.A0_SHA if info is None else info["checkpoint_sha256"]
        if ranks["checkpoint_sha256"]!=expected:raise RuntimeError("Checkpoint identity mismatch")
        if info and (info["pair_manifest_sha256"]!=manifest["pairs_sha256"] or info["pairs"]!=O.N*O.PASSES):
            raise RuntimeError("Pair identity mismatch")
        metrics[arm]={};vectors[arm]={}
        for name in ("joint","visible"):
            order=np.asarray(ranks[name],dtype=int)
            if (order.shape!=(len(anchors),10) or (order<0).any() or (order>=O.V).any()
                or (order==np.asarray(anchors)[:,None]).any() or any(len(set(r))!=10 for r in order)):
                raise RuntimeError("Invalid ranks")
            mrr,hit,recall=r0.metrics_from_order(order,gold)
            metrics[arm][name]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"hit_count":int(hit.sum()),
               "Recall10":float(recall.mean()),"vs_W2V":ci(mrr-reference,clusters),
               "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
            vectors[arm][name]=mrr
            print(arm,name,metrics[arm][name]["MRR10"],metrics[arm][name]["hit_count"],flush=True)
    comparisons={}
    for a,b in (("O1","O0"),("O2","O1"),("O2","O0"),("O1","A0"),("O2","A0"),("O0","A0")):
        comparisons[f"{a}_vs_{b}"]={name:ci(vectors[a][name]-vectors[b][name],clusters) for name in ("joint","visible")}
    candidates=[]
    for arm in ("O1","O2"):
        value=metrics[arm]["joint"]
        if all(value["MRR10"]-metrics[base]["joint"]["MRR10"]>=.01 and
               value["hit_count"]>=metrics[base]["joint"]["hit_count"] for base in ("A0","O0")):
            candidates.append(arm)
    result={"metrics":metrics,"comparisons":comparisons,"advance":candidates,
            "scope":"single-seed development, exact classical"}
    target=DIR/"evaluation.json"
    target.write_text(json.dumps(result,indent=2))
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_objective_alignment_v1_seed1808") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="remote_simulator",
          model_family="word2energy_128_selector_objective_alignment",energy_convention="E=-b*s-J*s*s; joint log Bhattacharyya or signed partition score",
          variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
          sampler_schedule="exact contrastive SGD, five negatives",seed=O.SEED,data_hash=manifest["source_sha256"],
          data_split="Plan A pass1 train-only; fixed historical WordNet development",
          graph_summary="149 spin star bank, two-colour; O0 paired 298 spins",
          limitations="single-seed development; joint readout uses latent gauge, secondary visible marginal"),
          {"pair_manifest":manifest,"source_sha":sha256_file(ROOT/"word_energy/w2e/objective_alignment.py"),
           "protocol_sha":sha256_file(ROOT/"notes/W2E_OBJECTIVE_ALIGNMENT_PROTOCOL.md")})
        for arm,readouts in metrics.items():
            for name,values in readouts.items():
                mlflow.log_metrics({f"{arm}_{name}_{k}":values[k] for k in ("MRR10","Hit10","Recall10","hit_count")})
        for path in (target,DIR/"manifest.json",ROOT/"notes/W2E_OBJECTIVE_ALIGNMENT_PROTOCOL.md"):
            mlflow.log_artifact(str(path))
        for arm in ("O0","O1","O2"):
            mlflow.log_artifact(str(DIR/arm/"done.json"),arm)
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
