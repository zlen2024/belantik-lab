"""Evaluate S4 exact recipe controls on the fixed dev panel."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,scale_selector
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
BASE=ROOT/"experiments/w2e/corpus103";OUT=BASE/"w2e_recipe_s1803"
def main():
    meta=json.loads((OUT/"done.json").read_text())
    vocab,idx,panel=big.load_panel()
    anchors=np.array([idx[p["anchor"]] for p in panel]);gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    specs={"v1":json.loads((BASE/"runs/selector_128_s17_295ca5d31b73/result.json").read_text()),
           "batch64":json.loads((BASE/"thrml_rb_s1803_u65536/evaluation.json").read_text())["exact"],
           "word2vec":json.loads((BASE/"word2vec300_standard/done.json").read_text())}
    refs={k:np.array([v["mrr_by_anchor"][p["anchor"]] for p in panel]) for k,v in specs.items()}
    clusters=r0.clusters(panel);metrics={}
    for arm in ("prefix","spread"):
        with np.load(OUT/f"{arm}.npz") as f: scores=scale_selector.similarity(f["fields"],anchors)
        mrr,hit,recall=r0.metrics_from_order(r0.rank_rows(scores,anchors),gold)
        metrics[arm]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"Recall10":float(recall.mean()),
                      "deltas":{k:r0.cluster_bootstrap(mrr-r,clusters) for k,r in refs.items()},
                      "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
        refs[arm]=mrr
        print(arm,json.dumps({k:v for k,v in metrics[arm].items() if k!="mrr_by_anchor"}),flush=True)
    out=OUT/"evaluation.json";out.write_text(json.dumps(metrics,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_exact_recipe_control_s1803") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="remote_simulator",model_family="word2energy_selector_128",
          energy_convention="exact signed log partition ratio",variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
          sampler_schedule="exact gradient, fixed-noise contrastive SGD",seed=1803,data_hash="295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3",
          data_split="WT103 train, WordNet dev",graph_summary="298 spins logical graph",
          limitations="single-seed development control; spread changes exposure and ordering"),meta)
        for arm,row in metrics.items(): mlflow.log_metrics({f"{arm}_{k}":row[k] for k in ("MRR10","Hit10","Recall10")})
        for path in (out,OUT/"done.json",ROOT/"notes/W2E_THRML_SCALE_S4_RECIPE.md"):mlflow.log_artifact(str(path))
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
