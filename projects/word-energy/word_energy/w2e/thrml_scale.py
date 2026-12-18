"""Batched THRML continuation of the 128-visible selector embedding.

Sample selector spins in the full paired and cross-zero graphs; conditionally
average leaf moments exactly (Rao-Blackwell). Exact contrastive logits remain
on the classical host. No autodiff through sampling.
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

from word_energy.w2e import scale_selector as M
from word_energy.w2e.scale_independent import LAMBDA, batches

BATCH = 64
RATE = .02
SCHEDULES = ((2, 8, 16), (4, 16, 32), (8, 32, 64))
MAX_UPDATES = 2048
SEED = 1803


def make_sampler(chains, warmup, samples):
    left = [SpinNode() for _ in range(M.SPINS + M.BLOCKS)]
    right = [SpinNode() for _ in range(M.SPINS + M.BLOCKS)]
    nodes = left + right
    edges = [(side[M.SPINS+b], side[b*M.LEAVES+i]) for side in (left, right)
             for b in range(M.BLOCKS) for i in range(M.LEAVES)]
    edges += list(zip(left[:M.SPINS], right[:M.SPINS]))
    blocks = [Block(left[:M.SPINS] + right[M.SPINS:]), Block(right[:M.SPINS] + left[M.SPINS:])]
    reads = [Block(left[M.SPINS:]), Block(right[M.SPINS:])]
    schedule = SamplingSchedule(n_warmup=warmup, n_samples=samples, steps_per_sample=1)

    def pair(a, b, cross, key):
        bias = jnp.concatenate([a[:M.SPINS], a[-M.BLOCKS:], b[:M.SPINS], b[-M.BLOCKS:]])
        weights = jnp.concatenate([a[M.SPINS:-M.BLOCKS], b[M.SPINS:-M.BLOCKS], cross])
        ising = IsingEBM(nodes, edges, bias, weights, jnp.asarray(1., dtype=a.dtype))
        program = IsingSamplingProgram(ising, blocks, [])

        def chain(k):
            keys = jax.random.split(k, 3)
            init = [jax.random.bernoulli(keys[i], shape=(len(block.nodes),)) for i, block in enumerate(blocks)]
            x, y = sample_states(keys[2], program, schedule, init, [], reads)
            code = 2*x.astype(jnp.int32)+y.astype(jnp.int32)
            return jax.nn.one_hot(code, 4, dtype=a.dtype).mean(axis=0)

        frequencies = jax.vmap(chain)(jax.random.split(key, chains)).mean(axis=0)
        return conditional_moments(a, b, cross, frequencies)

    @jax.jit
    def sample(a, b, key):
        keys = jax.random.split(key, len(a)*2).reshape(len(a), 2)
        cross = jnp.asarray(LAMBDA, dtype=a.dtype)
        joint = jax.vmap(pair, in_axes=(0,0,None,0))(a, b, cross, keys[:,0])
        free = jax.vmap(pair, in_axes=(0,0,None,0))(a, b, jnp.zeros_like(cross), keys[:,1])
        return joint-free
    return sample


def conditional_moments(a, b, cross, frequencies):
    """Frequencies have shape (21,4), with code 2*(h>0)+(g>0)."""
    h, j, _ = M.unpack(a)
    g, k, _ = M.unpack(b)
    s = jnp.asarray([-1., -1., 1., 1.], dtype=a.dtype)
    t = jnp.asarray([-1., 1., -1., 1.], dtype=a.dtype)
    u = h[..., None, :] + j[..., None, :]*s[:, None]
    v = g[..., None, :] + k[..., None, :]*t[:, None]
    lam = cross[:M.VISIBLE].reshape(M.BLOCKS, M.LEAVES)
    # Marginal mean of a spin in an Ising pair, given both selectors.
    mx = jnp.tanh(u+jnp.arctanh(jnp.tanh(lam[:,None,:])*jnp.tanh(v)))
    my = jnp.tanh(v+jnp.arctanh(jnp.tanh(lam[:,None,:])*jnp.tanh(u)))
    p = frequencies[..., None]
    ax, ay = (p*mx).sum(axis=-2), (p*my).sum(axis=-2)
    cx, cy = (p*mx*s[:,None]).sum(axis=-2), (p*my*t[:,None]).sum(axis=-2)
    sx, sy = frequencies@s, frequencies@t
    uf, vf = a[M.VISIBLE:M.SPINS], b[M.VISIBLE:M.SPINS]
    cf = cross[M.VISIBLE:]
    fx = jnp.tanh(uf+jnp.arctanh(jnp.tanh(cf)*jnp.tanh(vf)))
    fy = jnp.tanh(vf+jnp.arctanh(jnp.tanh(cf)*jnp.tanh(uf)))
    return jnp.concatenate([ax.ravel(), fx, cx.ravel(), sx, ay.ravel(), fy, cy.ravel(), sy])


def train_stream(source, seed):
    with np.load(source, allow_pickle=False) as f:
        ids, count = f["ids"], f["count"]
    freq = count/count.sum()
    keep = np.ones_like(freq)
    positive = freq>0
    keep[positive] = np.minimum(1, np.sqrt(.001/freq[positive]) + .001/freq[positive])
    noise = count.astype(np.float64)**.75
    cdf = np.cumsum(noise/noise.sum())
    cdf[-1] = 1.
    rng = np.random.default_rng(seed)
    for w, v in batches(ids, keep, rng):
        neg = np.searchsorted(cdf, rng.random((len(w), 5))).astype(np.int32)
        targets = np.column_stack([v, neg])
        for lo in range(0, len(w), BATCH):
            yield w[lo:lo+BATCH], targets[lo:lo+BATCH]


def exact_gradient(a, b, bias):
    def loss(a,b,bias):
        logits = M.score(a[:,None,:], b, LAMBDA)+bias
        return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
    return jax.value_and_grad(loss, argnums=(0,1,2))(a,b,bias)


def sampled_gradient(sampler, a, b, bias, key):
    logits = M.score(a[:,None,:], b, LAMBDA)+bias
    loss = (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
    coeff = jax.nn.sigmoid(logits).at[:,0].add(-1.)
    fa = jnp.repeat(a, b.shape[1], axis=0)
    fb = b.reshape(-1, M.PARAMETERS)
    m = sampler(fa,fb,key).reshape(len(a),b.shape[1],2,M.PARAMETERS)
    weighted = coeff[...,None,None]*m
    return loss, (weighted[:,:,0,:].sum(axis=1), weighted[:,:,1,:], coeff.sum())


def gradient_vector(grad):
    return np.concatenate([np.asarray(x).ravel() for x in grad])


def audit(rows, bias, fixtures):
    reference = [gradient_vector(exact_gradient(rows[w],rows[v],bias)[1]) for w,v in fixtures]
    reports = []
    for schedule in SCHEDULES:
        sampler = make_sampler(*schedule)
        run = jax.jit(lambda a,b,q,key: sampled_gradient(sampler,a,b,q,key))
        errors, biases = [], []
        start=time.monotonic()
        for index, (w,v) in enumerate(fixtures):
            ref=reference[index]
            replicates=[]
            for rep in range(4):
                key=jax.random.fold_in(jax.random.key(SEED),100*index+rep)
                delta=gradient_vector(run(rows[w],rows[v],bias,key)[1])-ref
                replicates.append(delta/max(np.linalg.norm(ref),1e-12))
            errors.append(float(np.mean([np.linalg.norm(e) for e in replicates])))
            biases.append(float(np.linalg.norm(np.mean(replicates,axis=0))))
        report={"schedule":list(schedule),"relative_error":errors,"mean_error":biases,
                "seconds":time.monotonic()-start}
        report["passed"]=max(errors)<=.6 and max(biases)<=.32
        reports.append(report)
        print("AUDIT",json.dumps(report),flush=True)
        if report["passed"]:
            return schedule,reports
    return None,reports


def train(source, checkpoint, out, commit=lambda:None, updates=MAX_UPDATES):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").exists():
        raise RuntimeError("Run output already exists; use a new immutable run directory")
    with np.load(checkpoint,allow_pickle=False) as f:
        original=jnp.asarray(f["fields"],dtype=jnp.float32)
        bias=jnp.asarray(f["bias"],dtype=jnp.float32)
    audit_stream=train_stream(source,SEED+1)
    fixtures=[next(audit_stream) for _ in range(3)]
    schedule,reports=audit(original,bias,fixtures)
    (out/"audit.json").write_text(json.dumps(reports,indent=2))
    commit()
    if schedule is None:
        result={"verdict":"gradient_audit_fail","audit":reports}
        (out/"done.json").write_text(json.dumps(result,indent=2))
        commit()
        return result
    sampler=make_sampler(*schedule)
    def update_sample(h,q,w,v,key):
        loss,(dw,dv,db)=sampled_gradient(sampler,h[w],h[v],q,key)
        return h.at[w].add(-RATE*dw).at[v].add(-RATE*dv),q-RATE*db/BATCH,loss
    def update_exact(h,q,w,v):
        loss,(dw,dv,db)=exact_gradient(h[w],h[v],q)
        return h.at[w].add(-RATE*dw).at[v].add(-RATE*dv),q-RATE*db/BATCH,loss
    hybrid_step=jax.jit(update_sample,donate_argnums=(0,))
    exact_step=jax.jit(update_exact,donate_argnums=(0,))
    hybrid=original.copy()
    exact=original.copy()
    hb,eb=bias,bias
    history=[]
    sums=np.zeros(2)
    start=time.monotonic()
    stream=train_stream(source,SEED)
    # Longer continuations checkpoint four times, avoiding repeated large writes.
    report_every=max(128, updates//16)
    checkpoint_every=max(512, updates//4)
    for t in range(updates):
        w,v=next(stream)
        hybrid,hb,hloss=hybrid_step(hybrid,hb,w,v,jax.random.fold_in(jax.random.key(SEED),t))
        exact,eb,eloss=exact_step(exact,eb,w,v)
        sums += [float(hloss),float(eloss)]
        if (t+1)%report_every==0 or (t+1)%checkpoint_every==0 or t+1==updates:
            record={"updates":t+1,"pairs":(t+1)*BATCH,"hybrid_loss":float(sums[0]/((t+1)*BATCH)),
                    "exact_loss":float(sums[1]/((t+1)*BATCH)),"seconds":time.monotonic()-start}
            if not np.isfinite(sums).all():
                raise RuntimeError("Nonfinite loss")
            history.append(record)
            print("TRAIN",json.dumps(record),flush=True)
            if (t+1)%checkpoint_every==0 or t+1==updates:
                for arm,h,q in (("hybrid",hybrid,hb),("exact",exact,eb)):
                    path=out/f"{arm}.npz"
                    temporary=path.with_suffix(".tmp.npz")
                    np.savez(temporary,fields=np.asarray(h),bias=np.asarray(q),lam=LAMBDA,
                             history=json.dumps(history))
                    temporary.replace(path)
                (out/"progress.json").write_text(json.dumps(history,indent=2))
                commit()
    result={"verdict":"completed","schedule":list(schedule),"updates":updates,"pairs":updates*BATCH,
            "seed":SEED,"rate":RATE,"history":history,"audit":reports,
            "device":jax.devices()[0].device_kind,"jax":jax.__version__}
    (out/"done.json").write_text(json.dumps(result,indent=2))
    commit()
    return result
