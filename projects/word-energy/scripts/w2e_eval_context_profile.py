"""Local development-only evaluation of the fixed train-landmark profile readout."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0
from word_energy.tracking import RunContract,tracking_uri,log_contract,sha256_file
BASE=ROOT/"experiments/w2e/corpus103"
OUT=BASE/"context_profiles_s1805"

def main():
    meta=json.loads((OUT/"done.json").read_text())
    vocab,idx,panel=big.load_panel()
    anchors=np.array([idx[p["anchor"]] for p in panel])
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    existing={
        "v1":json.loads((BASE/"runs/selector_128_s17_295ca5d31b73/result.json").read_text()),
        "s1":json.loads((BASE/"thrml_rb_s1803_u2048/evaluation.json").read_text())["hybrid"],
        "s2":json.loads((BASE/"thrml_rb_s1803_u65536/evaluation.json").read_text())["hybrid"]}
    ref=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    word2vec=np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
    results={}
    for name,old in existing.items():
        profiles=np.load(OUT/f"{name}.npy",allow_pickle=False)
        profiles-=profiles.mean(axis=1,keepdims=True)
        norm=np.linalg.norm(profiles,axis=1,keepdims=True)
        profiles=np.divide(profiles,norm,out=np.zeros_like(profiles),where=norm>0)
        scores=profiles[anchors]@profiles.T
        mrr,hit,recall=r0.metrics_from_order(r0.rank_rows(scores,anchors),gold)
        base=np.array([old["mrr_by_anchor"][p["anchor"]] for p in panel])
        results[name]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"Recall10":float(recall.mean()),
                       "BC_MRR10":old["MRR10"],"profile_minus_BC":r0.cluster_bootstrap(mrr-base,clusters),
                       "profile_minus_W2V":r0.cluster_bootstrap(mrr-word2vec,clusters),
                       "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
        print(name,json.dumps({k:v for k,v in results[name].items() if k!="mrr_by_anchor"}),flush=True)
    path=OUT/"evaluation.json"
    path.write_text(json.dumps(results,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_context_profiles_s1805") as run:
        contract=RunContract(execution_tier="classical",device_class="remote_simulator",
            model_family="word2energy_selector_128",energy_convention="exact signed partition score",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
            sampler_schedule="none: exact context score profiles, centered cosine",
            seed=1805,data_hash="295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3",
            data_split="train-only landmark selection; WordNet development ranking",
            graph_summary="298 logical spins per exact score",
            limitations="exploratory readout on previously examined development panel; no training")
        log_contract(mlflow,contract,meta)
        for name,row in results.items():
            mlflow.log_metrics({f"{name}_{k}":row[k] for k in ("MRR10","Hit10","Recall10")})
        mlflow.log_artifact(str(path)); mlflow.log_artifact(str(OUT/"done.json"))
        print("MLflow",run.info.run_id)
if __name__=="__main__":
    main()
