"""Scalable Word2Energy with exact independent-spin (J=0) partition ratios."""
import json
import math
import time
from pathlib import Path

import numpy as np

SPINS, PASSES, BATCH, BLOCK = 128, 5, 2048, 1_000_000
NEGATIVES, SEED, WINDOW = 5, 17, 5
LAMBDA = np.r_[np.full(SPINS // 2, .7), np.full(SPINS // 2, -.7)].astype(np.float32)


def batches(ids, keep, rng):
    for lo in range(0, len(ids), BLOCK):
        raw = ids[lo:lo + BLOCK]
        selected = raw[(raw < 0) | (rng.random(len(raw)) < keep[np.maximum(raw, 0)])]
        positions = np.flatnonzero(selected >= 0)
        groups = np.cumsum(selected < 0)
        radii = rng.integers(1, WINDOW + 1, len(positions))
        words, contexts = [], []
        for delta in (*range(-WINDOW, 0), *range(1, WINDOW + 1)):
            dst = positions + delta
            inside = (dst >= 0) & (dst < len(selected)) & (radii >= abs(delta))
            src, dst = positions[inside], dst[inside]
            valid = (groups[src] == groups[dst]) & (selected[dst] >= 0) & (rng.random(len(src)) < .04)
            words.append(selected[src[valid]])
            contexts.append(selected[dst[valid]])
        w, v = np.concatenate(words), np.concatenate(contexts)
        order = rng.permutation(len(w))
        for j in range(0, len(order) - BATCH + 1, BATCH):
            take = order[j:j+BATCH]
            yield w[take], v[take]


def pair_score(h, g, lam):
    """Exact log interaction ratio less the word-independent log cosh constant."""
    import jax.numpy as jnp
    return jnp.log1p(jnp.tanh(lam) * jnp.tanh(h) * jnp.tanh(g)).sum(axis=-1)


def train(source, out, commit=lambda: None, *, selector=False):
    import jax
    import jax.numpy as jnp
    if selector:
        from word_energy.w2e import scale_selector
    score_fn = scale_selector.score if selector else pair_score

    @jax.jit(donate_argnums=(0,))
    def step(h, bias, w, targets, rate):
        def objective(center, context, b):
            logits = score_fn(center[:, None, :], context, LAMBDA) + b
            return (jax.nn.softplus(-logits[:, 0]) + jax.nn.softplus(logits[:, 1:]).sum(axis=1)).sum()

        loss, (dw, dt, db) = jax.value_and_grad(objective, argnums=(0, 1, 2))(h[w], h[targets], bias)
        h = h.at[w].add(-rate * dw).at[targets].add(-rate * dt)
        return h, bias - rate * db / BATCH, loss

    with np.load(source, allow_pickle=False) as f:
        ids, count = f["ids"], f["count"]
    freq = count / count.sum()
    keep = np.ones_like(freq)
    positive = freq > 0
    keep[positive] = np.minimum(1, np.sqrt(.001 / freq[positive]) + .001 / freq[positive])
    noise = count.astype(np.float64) ** .75
    cdf = np.cumsum(noise / noise.sum())
    cdf[-1] = 1
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "fields.npz"
    if ckpt.exists():
        with np.load(ckpt, allow_pickle=False) as f:
            h, bias = jnp.asarray(f["fields"]), jnp.asarray(f["bias"])
            history = json.loads(str(f["history"]))
    else:
        rng = np.random.default_rng(SEED)
        initial = rng.normal(0, .15, (len(count), SPINS)).astype(np.float32)
        if selector:
            coupling = rng.normal(0, .08, (len(count), scale_selector.VISIBLE)).astype(np.float32)
            bias_fields = np.zeros((len(count), scale_selector.BLOCKS), dtype=np.float32)
            initial = np.column_stack((initial, coupling, bias_fields))
        h = jnp.asarray(initial)
        bias, history = jnp.asarray(-math.log(NEGATIVES), dtype=jnp.float32), []
    for epoch in range(len(history), PASSES):
        start = time.perf_counter()
        rng = np.random.default_rng([SEED, epoch])
        total = 0
        loss_sum = jnp.asarray(0., dtype=jnp.float32)
        rate = np.float32(.08 - .06 * epoch / (PASSES - 1))
        for w, v in batches(ids, keep, rng):
            neg = np.searchsorted(cdf, rng.random((BATCH, NEGATIVES))).astype(np.int32)
            targets = np.column_stack((v, neg))
            h, bias, loss = step(h, bias, w, targets, rate)
            total += len(w)
            loss_sum = loss_sum + loss
            if total % (128 * BATCH) == 0:
                loss_sum.block_until_ready()
        avg = float(loss_sum) / max(total, 1)
        if total == 0 or not np.isfinite(avg) or not np.isfinite(np.asarray(h)).all():
            raise RuntimeError("Training pass produced no pairs or a non-finite result")
        row = {"epoch": epoch + 1, "pairs": total, "loss": avg, "seconds": time.perf_counter() - start}
        history.append(row)
        partial = ckpt.with_suffix(".tmp.npz")
        np.savez(partial, fields=np.asarray(h), bias=np.asarray(bias), history=json.dumps(history), lam=LAMBDA)
        partial.replace(ckpt)
        commit()
        print(json.dumps(row), flush=True)
    return history
