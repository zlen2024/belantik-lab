"""Evaluate downloaded THRML and exact continuation checkpoints locally and log MLflow."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,scale_selector
from word_energy.tracking import RunContract,log_contract,sha256_file,tracking_uri

BASE=ROOT/"experiments/w2e/corpus103"
OUT=BASE/(sys.argv[1] if len(sys.argv)>1 else "thrml_rb_s1803_u2048")

def main():
    result=json.loads((OUT/"done.json").read_text())
    if result["verdict"]!="completed":
        raise RuntimeError("Training gate did not complete")
    vocab,idx,panel=big.load_panel()
    anchors=np.asarray([idx[p["anchor"]] for p in panel])
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    orig=json.loads((BASE/"runs/selector_128_s17_295ca5d31b73/result.json").read_text())
    ref=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    old=np.array([orig["mrr_by_anchor"][p["anchor"]] for p in panel])
    word2vec=np.array([ref["mrr_by_anchor"][p["anchor"]] for p in panel])
    metrics={}
    for arm in ("hybrid","exact"):
        path=OUT/f"{arm}.npz"
        with np.load(path,allow_pickle=False) as f:
            scores=scale_selector.similarity(f["fields"],anchors)
        mrr,hit,recall=r0.metrics_from_order(r0.rank_rows(scores,anchors),gold)
        metrics[arm]={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"Recall10":float(recall.mean()),
                      "delta_v1":r0.cluster_bootstrap(mrr-old,clusters),
                      "delta_word2vec":r0.cluster_bootstrap(mrr-word2vec,clusters),
                      "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
        print(arm,metrics[arm]["MRR10"],flush=True)
    h=np.array(list(metrics["hybrid"]["mrr_by_anchor"].values()))
    e=np.array(list(metrics["exact"]["mrr_by_anchor"].values()))
    metrics["hybrid_minus_exact"]=r0.cluster_bootstrap(h-e,clusters)
    target=OUT/"evaluation.json"
    target.write_text(json.dumps(metrics,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("word-energy-w2e")
    for arm in ("hybrid","exact"):
        with mlflow.start_run(run_name=f"{OUT.name}_{arm}") as run:
            chains,warmup,samples=result["schedule"]
            contract=RunContract(execution_tier="thrml_simulator" if arm=="hybrid" else "classical",
                device_class="remote_simulator",model_family="word2energy_selector_128",
                energy_convention="E=-sum(b*s)-sum(J*s*s); contrastive exact host score",
                variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
                sampler_schedule="THRML two-colour selector sampling with conditional leaf moments" if arm=="hybrid" else "exact autodiff",
                seed=result["seed"],data_hash="295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3",
                data_split="WT103 train only; WordNet development",
                graph_summary="298 spins, 380 edges, active degree max 6, two colours",
                limitations="single seed and short continuation; previously examined development panel; simulator only",
                chain_count=chains if arm=="hybrid" else None,burn_in=warmup if arm=="hybrid" else None,
                sample_count=samples if arm=="hybrid" else None)
            source_sha = ("431a838db02720f1ee17803fc0078f9d8bc6e164c345643406efcf9af0d3adfe"
                          if OUT.name.endswith("u2048") else "fc4ecf9f0e4a5b2d4dbf209eaf58a6476c17fa6a193882c9f57913b2843e05a6")
            log_contract(mlflow,contract,{"run":result,"arm":arm,
                                        "checkpoint_sha256":sha256_file(OUT/f"{arm}.npz"),
                                        "trainer_sha256":source_sha})
            mlflow.log_metrics({k:metrics[arm][k] for k in ("MRR10","Hit10","Recall10")})
            mlflow.log_metric("positive_pairs",result["pairs"])
            mlflow.log_artifact(str(target))
            for name in ("done.json","audit.json","progress.json"):
                mlflow.log_artifact(str(OUT/name))
            print("MLflow",arm,run.info.run_id,flush=True)

if __name__=="__main__":
    main()
