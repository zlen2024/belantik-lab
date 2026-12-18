"""Word2Energy selector checkpoint: THRML moment-gradient parity on full pair graphs."""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e import scale_selector as model
from word_energy.w2e.scale_independent import LAMBDA
from word_energy.tracking import sha256_file

jax.config.update("jax_enable_x64", True)
OUT = ROOT / "experiments/w2e/corpus103"
CHECKPOINT = OUT / "runs/selector_128_s17_295ca5d31b73/fields.npz"
TRAIN = OUT / "w2e_scale_train.npz"
RESULT = OUT / "thrml_selector_f1.json"
SEED, CHAINS, WARMUP, SAMPLES = 1801, 32, 128, 1024
NODES_PER_WORD = model.SPINS + model.BLOCKS


def pair_graph():
    left = [SpinNode() for _ in range(NODES_PER_WORD)]
    right = [SpinNode() for _ in range(NODES_PER_WORD)]
    internal = [(side[model.SPINS + b], side[b * model.LEAVES + i])
                for side in (left, right) for b in range(model.BLOCKS)
                for i in range(model.LEAVES)]
    cross = list(zip(left[:model.SPINS], right[:model.SPINS]))
    blocks = [Block(left[:model.SPINS] + right[model.SPINS:]),
              Block(right[:model.SPINS] + left[model.SPINS:])]
    color = {n: c for c, block in enumerate(blocks) for n in block.nodes}
    assert all(color[u] != color[v] for u, v in internal + cross)
    degree = {node: 0 for node in left + right}
    for u, v in internal + cross:
        degree[u] += 1
        degree[v] += 1
    assert len(internal + cross) == 380 and max(degree.values()) == 6
    return left + right, internal + cross, blocks, [Block(left), Block(right)]


def parameters(left, right, cross):
    return (jnp.concatenate([left[:model.SPINS], left[-model.BLOCKS:],
                             right[:model.SPINS], right[-model.BLOCKS:]]),
            jnp.concatenate([left[model.SPINS:-model.BLOCKS],
                             right[model.SPINS:-model.BLOCKS], cross]))


def features(states):
    spins = 2.0 * states.astype(jnp.float64) - 1.0
    leaves = spins[..., :model.VISIBLE].reshape(spins.shape[:-1] + (model.BLOCKS, model.LEAVES))
    selectors = spins[..., model.SPINS:]
    coupling = (leaves * selectors[..., :, None]).reshape(spins.shape[:-1] + (model.VISIBLE,))
    return jnp.concatenate([spins[..., :model.SPINS], coupling, selectors], axis=-1)


def make_sampler():
    nodes, edges, blocks, reads = pair_graph()
    schedule = SamplingSchedule(n_warmup=WARMUP, n_samples=SAMPLES, steps_per_sample=1)

    @jax.jit
    def sample(left, right, cross, key):
        b, w = parameters(left, right, cross)
        ising = IsingEBM(nodes, edges, b, w, jnp.array(1.0))
        program = IsingSamplingProgram(ising, blocks, [])

        def chain(k):
            keys = jax.random.split(k, 3)
            initial = [jax.random.bernoulli(keys[i], shape=(len(block.nodes),))
                       for i, block in enumerate(blocks)]
            sampled = sample_states(keys[2], program, schedule, initial, [], reads)
            values = jnp.concatenate([features(row) for row in sampled], axis=-1)
            halves = values.reshape(2, SAMPLES // 2, 2 * model.PARAMETERS)
            return values.mean(axis=0), halves.mean(axis=1), halves.var(axis=1, ddof=1)

        return jax.vmap(chain)(jax.random.split(key, CHAINS))

    return sample


def diagnostics(result):
    mean, split_means, split_var = map(np.asarray, result)
    split_means = split_means.reshape(2 * CHAINS, -1)
    within = split_var.reshape(2 * CHAINS, -1).mean(axis=0)
    between = split_means.var(axis=0, ddof=1)
    variance = (1 - 2 / SAMPLES) * within + between
    nonconstant = within > 0
    rhat = np.sqrt(variance[nonconstant] / within[nonconstant])
    return mean, {"max_split_rhat": float(rhat.max()),
                  "constant_features": int(((within == 0) & (between == 0)).sum()),
                  "stuck_disagreeing_features": int(((within == 0) & (between > 0)).sum())}


def choose_pairs():
    rng = np.random.default_rng(SEED)
    with np.load(TRAIN, allow_pickle=False) as data:
        ids, counts = data["ids"][:1_000_000], data["count"]
    eligible = np.flatnonzero((ids[:-1] >= 0) & (ids[1:] >= 0))
    selected = rng.choice(eligible, 2, replace=False)
    noise = counts.astype(np.float64) ** .75
    other = int(rng.choice(len(noise), p=noise/noise.sum()))
    return [(int(ids[p]), int(ids[p+1])) for p in selected] + [(int(ids[selected[0]]), other)]


def main():
    start = time.perf_counter()
    with np.load(CHECKPOINT, allow_pickle=False) as data:
        rows = data["fields"]
    assert rows.shape[1] == model.PARAMETERS
    pairs = choose_pairs()
    sampler = make_sampler()
    weights = jnp.asarray(LAMBDA, dtype=jnp.float64)
    grad = jax.jit(jax.grad(model.score, argnums=(0, 1)))
    records = []
    for index, (w, v) in enumerate(pairs):
        a, b = jnp.asarray(rows[w], dtype=jnp.float64), jnp.asarray(rows[v], dtype=jnp.float64)
        key = jax.random.fold_in(jax.random.key(SEED), index)
        keys = jax.random.split(key)
        joined, join_diag = diagnostics(sampler(a, b, weights, keys[0]))
        separated, sep_diag = diagnostics(sampler(a, b, jnp.zeros_like(weights), keys[1]))
        expected = np.concatenate([np.asarray(x) for x in grad(a, b, weights)])
        sampled = joined.mean(axis=0) - separated.mean(axis=0)
        error = sampled - expected
        rmse, max_error = float(np.sqrt(np.mean(error ** 2))), float(np.abs(error).max())
        se = np.sqrt((joined.var(axis=0, ddof=1) + separated.var(axis=0, ddof=1)) / CHAINS)
        valid = se > 0
        passed = (rmse <= .015 and max_error <= .06 and
                  all(d["max_split_rhat"] <= 1.05 and d["stuck_disagreeing_features"] == 0
                      for d in (join_diag, sep_diag)))
        records.append({"pair": [w, v], "kind": "positive" if index < 2 else "noise",
                        "rmse": rmse, "max_error": max_error, "max_chain_se": float(se.max()),
                        "max_standardized_error": float(np.max(np.abs(error[valid]/se[valid]))),
                        "joined": join_diag, "separated": sep_diag, "passed": bool(passed)})
        print(json.dumps(records[-1]), flush=True)
    payload = {"verdict": "fixture_pass" if all(r["passed"] for r in records) else "fixture_fail",
               "seed": SEED, "chains": CHAINS, "warmup": WARMUP, "samples": SAMPLES,
               "nodes": 298, "edges": 380, "max_degree": 6, "checkpoint_sha256": sha256_file(CHECKPOINT),
               "train_sha256": sha256_file(TRAIN), "pairs": records, "seconds": time.perf_counter()-start}
    RESULT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload), flush=True)
    return payload


if __name__ == "__main__":
    main()
