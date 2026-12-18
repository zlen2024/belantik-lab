"""Matched short continuation using THRML moments and exact host contrastive logits."""
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit

from w2e_thrml_bridge import (CHAINS, CHECKPOINT, OUT, RESULT, SAMPLES, TRAIN, WARMUP,
                              diagnostics, make_sampler, model, LAMBDA, sha256_file)

SEED, UPDATES, RATE = 1802, 4, .02
PILOT = OUT / "thrml_selector_pilot.json"
PATCH = OUT / "thrml_selector_pilot_delta.npz"


def make_examples():
    rng = np.random.default_rng(SEED)
    with np.load(TRAIN, allow_pickle=False) as data:
        ids, counts = data["ids"][:1_000_000], data["count"]
    eligible = np.flatnonzero((ids[:-1] >= 0) & (ids[1:] >= 0))
    # Draw centers from four frequency groups of unique center types in the train slice.
    unique, inverse = np.unique(ids[eligible], return_inverse=True)
    order = np.argsort(counts[unique], kind="stable")
    groups = np.array_split(order, UPDATES)
    noise = counts.astype(np.float64) ** .75
    noise /= noise.sum()
    examples = []
    for group in groups:
        chosen = rng.choice(group)
        positions = eligible[inverse == chosen]
        pos = int(rng.choice(positions))
        negative = rng.choice(len(noise), size=5, p=noise)
        examples.append((int(ids[pos]), np.r_[ids[pos+1], negative]))
    return examples


def main():
    start = time.perf_counter()
    if json.loads(RESULT.read_text())["verdict"] != "fixture_pass":
        raise RuntimeError("Full-graph gradient fixture must pass before pilot")
    with np.load(CHECKPOINT, allow_pickle=False) as data:
        initial = data["fields"]
        init_bias = float(data["bias"])
    examples = make_examples()
    touched = np.unique(np.concatenate([np.r_[w, v] for w, v in examples]))
    lookup = {int(w): i for i, w in enumerate(touched)}
    original = initial[touched].copy().astype(np.float64)
    exact_rows, hybrid_rows = original.copy(), original.copy()
    exact_bias = hybrid_bias = init_bias
    weights = jnp.asarray(LAMBDA, dtype=jnp.float64)
    sampler = make_sampler()
    score = jax.jit(model.score)
    grad = jax.jit(jax.grad(model.score, argnums=(0, 1)))
    records = []

    def gradient(rows, bias, w, targets, iteration, sampled):
        delta = np.zeros_like(rows)
        center = rows[w]
        logits = np.asarray(score(center, rows[targets], weights)) + bias
        labels = np.r_[1., np.zeros(5)]
        coeff = expit(logits) - labels
        loss = float(np.logaddexp(0, logits).sum() - logits[0])
        checks = []
        for i, target in enumerate(targets):
            context = rows[target]
            exact = np.concatenate([np.asarray(x) for x in grad(center, context, weights)])
            moments = exact
            if sampled:
                key = jax.random.fold_in(jax.random.key(SEED), iteration * 6 + i)
                keys = jax.random.split(key)
                joint, jd = diagnostics(sampler(center, context, weights, keys[0]))
                free, fd = diagnostics(sampler(center, context, jnp.zeros_like(weights), keys[1]))
                moments = joint.mean(axis=0) - free.mean(axis=0)
                error = moments - exact
                check = {"rmse": float(np.sqrt(np.mean(error ** 2))),
                         "max_abs": float(np.abs(error).max()),
                         "max_rhat": max(jd["max_split_rhat"], fd["max_split_rhat"]),
                         "stuck": jd["stuck_disagreeing_features"] + fd["stuck_disagreeing_features"]}
                checks.append(check)
                if (check["rmse"] > .015 or check["max_abs"] > .06 or
                        check["max_rhat"] > 1.05 or check["stuck"]):
                    raise RuntimeError(f"Sampler gate failed at update {iteration}, pair {i}: {check}")
            a, b = np.split(moments, 2)
            delta[w] += coeff[i] * a
            delta[target] += coeff[i] * b
        return delta, float(coeff.sum()), loss, checks

    for step, (word, contexts) in enumerate(examples):
        w, targets = lookup[word], [lookup[int(c)] for c in contexts]
        # Exact gradient on the same hybrid state isolates sampler error.
        ref, ref_b, loss, _ = gradient(hybrid_rows, hybrid_bias, w, targets, step, False)
        found, found_b, hybrid_loss, checks = gradient(hybrid_rows, hybrid_bias, w, targets, step, True)
        np.testing.assert_equal(ref_b, found_b)
        np.testing.assert_equal(loss, hybrid_loss)
        g, gb, exact_loss, _ = gradient(exact_rows, exact_bias, w, targets, step, False)
        hybrid_rows -= RATE * found
        exact_rows -= RATE * g
        hybrid_bias -= RATE * found_b
        exact_bias -= RATE * gb
        records.append({"update": step+1, "center": word, "targets": contexts.tolist(),
                        "exact_train_loss": exact_loss, "hybrid_train_loss": hybrid_loss,
                        "gradient_relative_error": float(np.linalg.norm(found-ref)/max(np.linalg.norm(ref), 1e-12)),
                        "trajectory_relative_error": float(np.linalg.norm(hybrid_rows-exact_rows) /
                                                           max(np.linalg.norm(exact_rows-original), 1e-12)),
                        "max_pair_rmse": max(c["rmse"] for c in checks),
                        "max_pair_abs": max(c["max_abs"] for c in checks),
                        "max_pair_rhat": max(c["max_rhat"] for c in checks)})
        print(json.dumps(records[-1]), flush=True)
    np.savez_compressed(PATCH, ids=touched, exact_rows=exact_rows, hybrid_rows=hybrid_rows,
                        exact_bias=exact_bias, hybrid_bias=hybrid_bias)
    result = {"verdict": "short_pilot_completed", "updates": UPDATES, "positive_pairs": UPDATES,
              "scored_pairs": UPDATES*6, "seed": SEED, "rate": RATE,
              "checkpoint_sha256": sha256_file(CHECKPOINT), "train_sha256": sha256_file(TRAIN),
              "chains": CHAINS, "warmup": WARMUP, "samples": SAMPLES, "records": records,
              "seconds": time.perf_counter()-start,
              "limitations": "four single-example updates, no semantic evaluation; exact host logits; gradient gate only"}
    PILOT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
