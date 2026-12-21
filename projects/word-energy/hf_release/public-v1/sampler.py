"""Sampler used by the v1 uncached inference benchmark."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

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



