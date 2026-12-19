"""One frozen A0 selector-gauge readout experiment and pre-evaluation fixture."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import gauge_affinity as G, objective_alignment as O, plan_a,big,r0
from word_energy.tracking import tracking_uri,log_contract,RunContract,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/"experiments/w2e/gauge_affinity_v1"
A0=ROOT/"experiments/w2e/plan_a_v1/seed17/A0/final.npz"
OLD=ROOT/"experiments/w2e/objective_alignment_v1"
BASE=ROOT/"experiments/w2e/corpus103"

def fixture(real):
    rng=np.random.default_rng(1810)
    rows=np.vstack([rng.normal(0,.5,(8,275)),real[:8].astype(np.float64)])
    anchors=np.arange(len(rows))
    raw,aligned=G.similarities(rows,anchors)
    np.testing.assert_allclose(raw,O.joint_similarity(rows,anchors),atol=1e-11)
    visible=plan_a.similarity(rows,anchors,128)
    tolerance=2e-10
    assert np.all(raw<=aligned+tolerance) and np.all(aligned<=visible+tolerance)
    np.testing.assert_allclose(aligned,aligned.T,atol=tolerance)
    np.testing.assert_allclose(np.diag(aligned),0,atol=tolerance)
    _,new=G.similarities(G.relabel(rows,rng.choice([-1,1],size=(len(rows),21))),anchors)
    np.testing.assert_allclose(new,aligned,atol=tolerance)
    # Analytic partition value independently selects each module orientation.
    import jax
    jax.config.update("jax_enable_x64",True)
    a,b=rows[2],rows[5]
    flip=G.relabel(b[None,:],-np.ones((1,21)))[0]
    terms=lambda x,y:np.asarray(O.partition_terms((x+y)/2)-.5*(O.partition_terms(x)+O.partition_terms(y)))
    same,other=terms(a,b),terms(a,flip)
    expect=np.maximum(same[:21],other[:21]).sum()+same[21:].sum()
    np.testing.assert_allclose(aligned[2,5],expect,atol=tolerance)
    return {"max_raw_parity":float(np.max(np.abs(raw-O.joint_similarity(rows,anchors)))),
            "max_gauge_error":float(np.max(np.abs(new-aligned))),
            "partition_error":float(abs(expect-aligned[2,5])),
            "max_visible_upper_violation":float(np.max(aligned-visible))}

def main():
    if sha256_file(A0)!=O.A0_SHA:raise RuntimeError("Wrong A0 checkpoint")
    with np.load(A0,allow_pickle=False) as f: rows=f["fields"]
    checks=fixture(rows)
    print("FIXTURE",json.dumps(checks),flush=True)
    _,idx,panel=big.load_panel()
    anchors=np.array([idx[p["anchor"]] for p in panel])
    gold=[set(idx[g] for g in p["gold_in_vocab"]) for p in panel]
    clusters=r0.clusters(panel)
    old=json.loads((OLD/"evaluation.json").read_text())["metrics"]["A0"]["joint"]
    old_ranks=json.loads((OLD/"A0/rankings.json").read_text())["joint"]
    ref=json.loads((BASE/"word2vec300_standard/done.json").read_text())
    raw,aligned=G.similarities(rows,anchors)
    raw_order=r0.rank_rows(raw,anchors)[:,:10]
    if not np.array_equal(raw_order,np.asarray(old_ranks)):
        raise RuntimeError("Raw joint top10 replay mismatch")
    order=r0.rank_rows(aligned,anchors)
    mrr,hit,recall=r0.metrics_from_order(order,gold)
    references={"raw":old,"word2vec":ref}
    comparisons={name:ci(mrr-np.array([r["mrr_by_anchor"][p["anchor"]] for p in panel]),clusters)
                 for name,r in references.items()}
    result={"MRR10":float(mrr.mean()),"Hit10":float(hit.mean()),"hit_count":int(hit.sum()),"Recall10":float(recall.mean()),
            "raw_MRR10":old["MRR10"],"raw_hit_count":old["hit_count"],
            "comparison":comparisons,"fixture":checks,"raw_top10_parity":len(anchors),
            "checkpoint_sha256":O.A0_SHA,"development_win":float(mrr.mean())>ref["MRR10"] and int(hit.sum())>=20,
            "mrr_by_anchor":dict(zip([p["anchor"] for p in panel],map(float,mrr))),"top10":order[:,:10].tolist()}
    DIR.mkdir(parents=True,exist_ok=True)
    target=DIR/"evaluation.json";target.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ("mrr_by_anchor","top10")}),flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment("word-energy-w2e")
    with mlflow.start_run(run_name="w2e_gauge_joint_A0_seed17") as run:
        log_contract(mlflow,RunContract(execution_tier="classical",device_class="cpu_gpu_simulator",
            model_family="word2energy_selector128_A0",energy_convention="max per-block log BC over hidden selector label orientations",
            variable_encoding="spin {-1,+1}",beta_temperature_convention="beta=1",
            sampler_schedule="exact inference only",seed=1810,data_hash=O.PASS_SHA,
            data_split="historical WordNet development",graph_summary="21 independent 7-spin stars per word plus two free spins",
            limitations="one related checkpoint; previously examined development panel; exact host score; no hardware"),
            {"checkpoint_sha256":O.A0_SHA,"protocol_sha256":sha256_file(ROOT/"notes/W2E_GAUGE_AFFINITY_PROTOCOL.md")})
        mlflow.log_metrics({k:result[k] for k in ("MRR10","Hit10","hit_count","Recall10")})
        for file in (target,ROOT/"notes/W2E_GAUGE_AFFINITY_PROTOCOL.md"):mlflow.log_artifact(str(file))
        print("MLflow",run.info.run_id,flush=True)
if __name__=="__main__":main()
