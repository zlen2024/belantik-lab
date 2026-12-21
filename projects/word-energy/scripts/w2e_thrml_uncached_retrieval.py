"""Cache-free THRML single-word retrieval against the complete v1 vocabulary.

THRML samples the 149-spin word graph. A Rao-Blackwell estimate of each
selector probability is calculated from sampled leaves and the current Ising
couplings; the 64 states conditional on a selector are enumerated on the
host. This estimates the same visible-marginal overlap used in original
Word2Energy retrieval. Each minibatch is discarded after scoring.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e.portable_embedding import EnergyEmbedding
from word_energy.w2e.scale_selector import similarity
from word_energy.tracking import sha256_file, tracking_uri, RunContract, log_contract

OUT = ROOT / "experiments/w2e/corpus103"
MODEL = ROOT / "models/word2energy-v1"
WORD2VEC = OUT / "word2vec300_standard/word2vec300.npz"
STATES = np.array([[1 if n & (1 << (5-j)) else -1 for j in range(6)] for n in range(64)], dtype=np.float32)
BATCH = 512
WARMUP = 8
SAMPLES = 32
SEED = 1818


def make_sampler():
    visibles = [SpinNode() for _ in range(128)]
    selectors = [SpinNode() for _ in range(21)]
    nodes = visibles + selectors
    edges = [(selectors[b], visibles[b*6+i]) for b in range(21) for i in range(6)]
    blocks = [Block(visibles), Block(selectors)]
    schedule = SamplingSchedule(n_warmup=WARMUP, n_samples=SAMPLES, steps_per_sample=1)

    def one(h, j, a, key):
        ising = IsingEBM(nodes, edges, jnp.concatenate([h, a]), j.reshape(-1), jnp.array(1., dtype=h.dtype))
        program = IsingSamplingProgram(ising, blocks, [])
        keys = jax.random.split(key, 3)
        init = [jax.random.bernoulli(keys[i], shape=(len(block.nodes),)) for i, block in enumerate(blocks)]
        (trace,) = sample_states(keys[2], program, schedule, init, [], [blocks[0]])
        v = (2*trace[:, :126].astype(h.dtype)-1).reshape(SAMPLES, 21, 6)
        # E_{v ~ p(v)}[p(h=+1 | v)] = p(h=+1).
        return jax.nn.sigmoid(2*(a+(v*j).sum(axis=-1))).mean(axis=0)

    @jax.jit
    def batch(h, j, a, ids):
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(SEED), i))(ids)
        return jax.vmap(one)(h, j, a, keys)

    return batch


def roots(h, j, selector):
    fields = h[:, :126].reshape(-1, 21, 6)
    plus, minus = fields+j, fields-j
    def conditional(effective):
        logits = effective @ STATES.T
        lnz = np.logaddexp(effective, -effective).sum(axis=-1)
        return np.exp(logits-lnz[...,None])
    prob = selector[...,None]*conditional(plus)+(1-selector[...,None])*conditional(minus)
    out = np.sqrt(prob)
    free = h[:,126:]
    free_lp = free[...,None]*np.array([-1.,1.], dtype=h.dtype)-np.logaddexp(free,-free)[...,None]
    return out,np.exp(.5*free_lp)


def exact_selector(h,j,a):
    fields=h[:, :126].reshape(-1,21,6)
    plus,minus=fields+j,fields-j
    logodds=2*a+np.logaddexp(plus,-plus).sum(axis=-1)-np.logaddexp(minus,-minus).sum(axis=-1)
    return np.exp(-np.logaddexp(0.,-logodds))


def nearest(score, query_id, candidates=None):
    allowed = np.arange(len(score)) if candidates is None else np.asarray(candidates)
    allowed = allowed[allowed!=query_id]
    values=score[allowed]
    order=np.lexsort((allowed,-values))[:10]
    return allowed[order]


def report_top(vocab, indices, scores):
    return [{"word":vocab[i],"score":float(scores[i])} for i in indices]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--word",default="king")
    parser.add_argument("--limit",type=int,default=150000)
    parser.add_argument("--result",type=Path,default=OUT/"thrml_uncached_retrieval_king.json")
    parser.add_argument("--log",action="store_true")
    args=parser.parse_args()
    start=time.perf_counter()
    model=EnergyEmbedding(MODEL)
    h=model.weights["visible_bias"]
    j=model.weights["selector_coupling"]
    a=model.weights["selector_bias"]
    vocab=model.vocab
    query_id=model.index[args.word]
    loaded=time.perf_counter()-start
    n=len(vocab)
    if args.limit<n:
        if args.limit<10:raise ValueError("limit must be at least ten")
        ids=np.r_[query_id,np.random.default_rng(SEED).choice(np.delete(np.arange(n),query_id),args.limit-1,replace=False)]
    else:
        ids=np.r_[query_id,np.arange(query_id),np.arange(query_id+1,n)]
    sampler=make_sampler()
    fixture_ids=ids[:BATCH]
    fixture_ids=np.pad(fixture_ids,(0,BATCH-len(fixture_ids)),mode="edge")
    t=time.perf_counter()
    trial=np.asarray(sampler(h[fixture_ids],j[fixture_ids],a[fixture_ids],fixture_ids.astype(np.uint32)))
    compile_and_fixture=time.perf_counter()-t
    oracle=exact_selector(h[fixture_ids],j[fixture_ids],a[fixture_ids])
    fixture_rmse=float(np.sqrt(np.mean((trial-oracle)**2)))
    print(json.dumps({"fixture_words":BATCH,"selector_probability_rmse":fixture_rmse,"compile_fixture_seconds":compile_and_fixture}),flush=True)
    scores=np.full(n,-np.inf,dtype=np.float64)
    t=time.perf_counter()
    sampling_seconds=0.
    readout_seconds=0.
    query_root=None
    for lo in range(0,len(ids),BATCH):
        b=ids[lo:lo+BATCH]
        count=len(b)
        padded=np.pad(b,(0,BATCH-count),mode="edge")
        t1=time.perf_counter()
        p=np.asarray(sampler(h[padded],j[padded],a[padded],padded.astype(np.uint32)))[:count]
        sampling_seconds+=time.perf_counter()-t1
        t2=time.perf_counter()
        p_root,free=roots(h[b],j[b],p)
        if query_root is None:
            query_root=p_root[0].copy(),free[0].copy()
        bc=(p_root*query_root[0]).sum(axis=-1)
        bc_free=(free*query_root[1]).sum(axis=-1)
        scores[b]=np.log(np.clip(bc,1e-30,1.)).sum(axis=-1,dtype=np.float64)+np.log(np.clip(bc_free,1e-30,1.)).sum(axis=-1,dtype=np.float64)
        readout_seconds+=time.perf_counter()-t2
        if lo==0 or (lo//BATCH)%25==0:
            print(json.dumps({"scanned":min(lo+count,len(ids)),"seconds":time.perf_counter()-t}),flush=True)
    ranked=nearest(scores,query_id,ids)
    total=time.perf_counter()-t
    exact_start=time.perf_counter()
    rows=np.concatenate([h,j.reshape(n,126),a],axis=1)
    local_query=int(np.flatnonzero(ids==query_id)[0])
    score_subset=similarity(rows[ids],[local_query])[0]
    exact_scores=np.full(n,-np.inf,dtype=np.float64)
    exact_scores[ids]=score_subset
    exact_rank=nearest(exact_scores,query_id,ids)
    exact_seconds=time.perf_counter()-exact_start
    w2v_load=time.perf_counter()
    with np.load(WORD2VEC,allow_pickle=False) as data:
        vectors=data["vectors"]
        w2v_index={word:i for i,word in enumerate(data["vocab"].tolist())}
    common=np.array([i for i in ids if vocab[i] in w2v_index])
    matching=vectors[[w2v_index[vocab[i]] for i in common]]
    qi=w2v_index[args.word]
    query=vectors[qi]
    w2v_load=time.perf_counter()-w2v_load
    timings=[]
    cosine=None
    for _ in range(3):
        t=time.perf_counter()
        norms=np.linalg.norm(matching,axis=1)
        cosine=(matching@query)/np.maximum(norms*np.linalg.norm(query),1e-12)
        w2v_score=np.full(n,-np.inf,dtype=np.float64);w2v_score[common]=cosine
        w2v_rank=nearest(w2v_score,query_id,common)
        timings.append(time.perf_counter()-t)
    norms=np.linalg.norm(matching,axis=1)
    matching/=np.maximum(norms[:,None],1e-12)
    normquery=query/np.linalg.norm(query)
    normalized=[]
    for _ in range(3):
        t=time.perf_counter()
        w2v_score[common]=matching@normquery
        w2v_rank=nearest(w2v_score,query_id,common)
        normalized.append(time.perf_counter()-t)
    result={"query":args.word,"device":str(jax.devices()[0]),"candidate_words":len(ids)-1,
            "word2vec_shared_candidates":len(common)-int(query_id in common),"batch":BATCH,"warmup":WARMUP,
            "samples":SAMPLES,"chains":1,"seed":SEED,"model_load_seconds":loaded,"compile_fixture_seconds":compile_and_fixture,
            "fixture_selector_probability_rmse":fixture_rmse,"thrml_total_seconds":total,"thrml_sampling_seconds":sampling_seconds,
            "thrml_readout_seconds":readout_seconds,"exact_no_cache_seconds":exact_seconds,
            "word2vec_load_seconds":w2v_load,"word2vec_raw_cosine_median_seconds":float(np.median(timings)),
            "word2vec_normalized_cosine_median_seconds":float(np.median(normalized)),
            "thrml_top10":report_top(vocab,ranked,scores),"exact_top10":report_top(vocab,exact_rank,exact_scores),
            "word2vec_top10":report_top(vocab,w2v_rank,w2v_score),
            "top10_overlap_exact":len(set(ranked)&set(exact_rank)),
            "score_mae":float(np.mean(np.abs(scores[ids]-exact_scores[ids]))),
            "limitations":"one query, one RNG seed; Rao-Blackwell hybrid readout on host; no persistent probability cache; no physical-chip execution"}
    args.result.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)
    if args.log:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri())
        mlflow.set_experiment("word-energy-w2e")
        with mlflow.start_run(run_name=f"thrml_uncached_retrieval_{args.word}") as run:
            log_contract(mlflow,RunContract(execution_tier="thrml_simulator",device_class="cpu_gpu_simulator",
                model_family="word2energy_selector_128",energy_convention="dimensionless Ising E=-sum(hs)-sum(Jss)",
                variable_encoding="{-1,+1}, THRML bool",beta_temperature_convention="beta=1",
                sampler_schedule="two-colour Gibbs; host Rao-Blackwell selector posterior and marginal overlap",
                seed=SEED,data_hash=sha256_file(MODEL/"model.safetensors"),data_split="full vocabulary; exploratory query",
                graph_summary="149 spins per word, 126 edges, max degree 6, two colours",
                limitations=result["limitations"],chain_count=1,burn_in=WARMUP,sample_count=SAMPLES),
                {"query":args.word,"batch":BATCH,"candidate_words":len(ids)-1,"cache":"none"})
            mlflow.log_metrics({key: result[key] for key in ("thrml_total_seconds","thrml_sampling_seconds","thrml_readout_seconds","exact_no_cache_seconds","word2vec_raw_cosine_median_seconds","top10_overlap_exact","score_mae","fixture_selector_probability_rmse")})
            mlflow.log_artifact(str(args.result))
            print("MLflow",run.info.run_id,flush=True)


if __name__=="__main__":
    main()
