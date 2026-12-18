"""Score already-frozen Plan A top-10 results locally; gold IDs never leave this evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,plan_a
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file

BASE=ROOT/"experiments/w2e/corpus103"
OUT=ROOT/"experiments/w2e/plan_a_v1"


def ci(diff,clusters):
    rng=np.random.default_rng(1807)
    sums=np.array([diff[c].sum() for c in clusters])
    count=np.array([len(c) for c in clusters])
    draw=rng.integers(0,len(clusters),size=(20_000,len(clusters)))
    means=sums[draw].sum(axis=1)/count[draw].sum(axis=1)
    return {"mean":float(diff.mean()),"L95":float(np.quantile(means,.025)),
            "U95":float(np.quantile(means,.975)),"clusters":len(clusters),"draws":20_000}


def evaluate(seed):
    import mlflow
    local=OUT/f"seed{seed}"
    manifest=json.loads((local/"manifest.json").read_text())
    vocab,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    reference=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    v1=json.loads((BASE/"runs/selector_128_s17_295ca5d31b73/result.json").read_text())
    ref=np.array([reference["mrr_by_anchor"][p["anchor"]] for p in panel])
    old=np.array([v1["mrr_by_anchor"][p["anchor"]] for p in panel])
    result={}
    final={}
    raw={}
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("word-energy-w2e")
    for arm in ("A0","A1","A2"):
        path=local/arm
        info=json.loads((path/"done.json").read_text())
        rankings=json.loads((path/"rankings.json").read_text())
        if (rankings["arm"]!=arm or rankings["seed"]!=seed or rankings["anchors"]!=anchors
            or info["pairs"]!=plan_a.PAIRS_PER_PASS*plan_a.PASSES):
            raise ValueError("Ranking or training identity mismatch")
        remote_manifest_hash=hashlib.sha256(json.dumps(manifest,indent=2).encode("utf-8")).hexdigest()
        if (len(info["history"])!=plan_a.PASSES or info["manifest_sha256"]!=remote_manifest_hash or
            any(row["manifest_sha256"]!=m["sha256"] or row["pairs"]!=plan_a.PAIRS_PER_PASS
                for row,m in zip(info["history"],manifest["passes"]))):
            raise ValueError("Pair manifest mismatch")
        result[arm]={}
        checks={x["name"]:x for x in info["checkpoints"]}
        if set(checks)!={"engineering","pass1","final"} or set(rankings["rankings"])!=set(checks):
            raise ValueError("Missing frozen checkpoints")
        for name,row in rankings["rankings"].items():
            if row["sha256"]!=checks[name]["sha256"]:
                raise ValueError("Checkpoint hash mismatch")
            rank=np.asarray(row["top10"],dtype=int)
            if (rank.shape!=(len(anchors),10) or (rank<0).any() or (rank>=len(vocab)).any()
                or (rank==np.array(anchors)[:,None]).any()
                or any(len(set(r))!=10 for r in rank)):
                raise ValueError("Invalid ranking")
            mrr,hit,recall=r0.metrics_from_order(rank,gold)
            result[arm][name]={"pairs":checks[name]["pairs"],"MRR10":float(mrr.mean()),
                             "Hit10":float(hit.mean()),"hit_count":int(hit.sum()),"Recall10":float(recall.mean()),
                             "vs_word2vec":ci(mrr-ref,clusters),"vs_v1":ci(mrr-old,clusters),
                             "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr)))}
            if name=="final":
                final[arm]=mrr
            print(arm,name,result[arm][name]["MRR10"],result[arm][name]["hit_count"],flush=True)
        raw[arm]=info
    if raw["A0"]["initial_fields_sha256"]!=raw["A1"]["initial_fields_sha256"]:
        raise ValueError("Tied/untied initialization mismatch")
    if raw["A1"]["parameter_count"]!=raw["A2"]["parameter_count"]:
        raise ValueError("Matched capacity control mismatch")
    result["comparisons"]={"A1_vs_A0":ci(final["A1"]-final["A0"],clusters),
                          "A2_vs_A0":ci(final["A2"]-final["A0"],clusters),
                          "A1_vs_A2":ci(final["A1"]-final["A2"],clusters)}
    a0=result["A0"]["final"]
    result["advance_to_confirmatory_seeds"]=any(
        result[a]["final"]["MRR10"]>a0["MRR10"] or result[a]["final"]["hit_count"]>a0["hit_count"]
        for a in ("A1","A2"))
    result["scope"]="single-seed development; no blind final; exact classical training"
    summary=local/"evaluation.json"
    summary.write_text(json.dumps(result,indent=2))
    for arm,info in raw.items():
        key=f"w2e_plan_a_{arm}_seed{seed}"
        found=mlflow.search_runs(filter_string=f"tags.w2e_key = '{key}' and attributes.status = 'FINISHED'",max_results=1)
        if not found.empty:
            print("MLflow existing",arm,found.iloc[0]["run_id"],flush=True)
            continue
        with mlflow.start_run(run_name=key) as run:
            spins=info["spins"]; selectors=spins//6
            contract=RunContract(execution_tier="classical",device_class="remote_simulator",
              model_family=f"word2energy_plan_a_{arm}",energy_convention="E=-sum(b*s)-sum(J*s*s), exact signed partition ratio",
              variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
              sampler_schedule="exact gradients, five negative samples, sparse SGD",
              seed=seed,data_hash=info["train_sha256"],data_split="WT103 train-only fixed manifest; WordNet dev",
              graph_summary=f"{2*(spins+selectors)} spins, {spins+12*selectors} edges, two colours",
              limitations="development panel; one seed per run; parameter-count and compute differ; no physical chip")
            log_contract(mlflow,contract,{"run":info,"manifest":manifest,"plan_sha256":sha256_file(ROOT/"notes/plan.md"),
                 "trainer_sha256":sha256_file(ROOT/"word_energy/w2e/plan_a.py")})
            mlflow.set_tag("w2e_key",key)
            mlflow.log_param("untied",info["untied"])
            mlflow.log_param("parameter_count",info["parameter_count"])
            for name,row in result[arm].items():
                mlflow.log_metrics({f"{name}_{k}":row[k] for k in ("MRR10","Hit10","Recall10","hit_count","pairs")})
            for file in (summary,local/"manifest.json",local/arm/"done.json",local/arm/"rankings.json",ROOT/"notes/plan.md"):
                mlflow.log_artifact(str(file))
            print("MLflow",arm,run.info.run_id,flush=True)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=17)
    args=parser.parse_args()
    evaluate(args.seed)
