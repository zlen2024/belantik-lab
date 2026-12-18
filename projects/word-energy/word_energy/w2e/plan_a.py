"""Parameter-matched exact Ising Skip-gram arms for Word2Energy Plan A."""
from __future__ import annotations
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from word_energy.w2e.scale_independent import batches, pair_score

BATCH = 2048
PAIRS_PER_PASS = 13_107_200
PASSES = 5
ENGINEERING_PAIRS = 4_194_304
ARMS = {"A0": (128, False), "A1": (128, True), "A2": (256, False)}
TRAIN_SHA = "295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def layout(spins):
    blocks = spins // 6
    return blocks, 6 * blocks, spins + 7 * blocks


def couplings(spins):
    return np.r_[np.full(spins // 2, .7), np.full(spins - spins // 2, -.7)].astype(np.float32)


def unpack(row, spins):
    blocks, visible, params = layout(spins)
    if row.shape[-1] != params:
        raise ValueError("Wrong parameter layout")
    shape = row.shape[:-1] + (blocks, 6)
    return (row[..., :visible].reshape(shape),
            row[..., spins:spins+visible].reshape(shape),
            row[..., spins+visible:])


def score(left, right, lam):
    import jax
    import jax.numpy as jnp
    spins = len(lam)
    blocks, visible, _ = layout(spins)
    def conditional(row):
        h, j, a = unpack(row, spins)
        sign = jnp.asarray([-1, 1], dtype=row.dtype)
        effective = h[..., None, :, :] + sign[:, None, None] * j[..., None, :, :]
        norm = sign[:, None] * a[..., None, :] + jnp.logaddexp(effective, -effective).sum(axis=-1)
        return jnp.tanh(effective), jax.nn.log_softmax(norm, axis=-2)
    u, lu = conditional(left)
    v, lv = conditional(right)
    ratio = jnp.log1p(jnp.tanh(lam[:visible]).reshape(blocks, 6)
                     * u[..., :, None, :, :] * v[..., None, :, :, :]).sum(axis=-1)
    block_scores = jax.scipy.special.logsumexp(ratio + lu[..., :, None, :] + lv[..., None, :, :],
                                              axis=(-3, -2))
    return block_scores.sum(axis=-1) + pair_score(left[..., visible:spins],
                                                   right[..., visible:spins], lam[visible:])


def initial(vocab_size, spins, seed):
    blocks, visible, _ = layout(spins)
    rng = np.random.default_rng(seed)
    h = rng.normal(0, .15, (vocab_size, spins)).astype(np.float32)
    j = rng.normal(0, .08, (vocab_size, visible)).astype(np.float32)
    return np.column_stack([h, j, np.zeros((vocab_size, blocks), dtype=np.float32)])


def gradient(center, context, bias, lam):
    import jax
    import jax.numpy as jnp
    def loss(a, b, q):
        logits = score(a[:, None, :], b, lam) + q
        return (jax.nn.softplus(-logits[:, 0]) + jax.nn.softplus(logits[:, 1:]).sum(axis=1)).sum()
    return jax.value_and_grad(loss, argnums=(0, 1, 2))(center, context, bias)


def make_step(spins, untied):
    import jax
    import jax.numpy as jnp
    lam = jnp.asarray(couplings(spins))
    if untied:
        @jax.jit(donate_argnums=(0, 1))
        def step(q, k, bias, w, v, rate):
            loss, (dq, dk, db) = gradient(q[w], k[v], bias, lam)
            return q.at[w].add(-rate*dq), k.at[v].add(-rate*dk), bias-rate*db/len(w), loss
    else:
        @jax.jit(donate_argnums=(0,))
        def step(q, k, bias, w, v, rate):
            loss, (dq, dk, db) = gradient(q[w], q[v], bias, lam)
            return q.at[w].add(-rate*dq).at[v].add(-rate*dk), k, bias-rate*db/len(w), loss
    return step


def atomic_json(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def prepare(source, directory, seed, commit=lambda: None):
    directory.mkdir(parents=True, exist_ok=True)
    source_hash = sha(source)
    if source_hash != TRAIN_SHA:
        raise RuntimeError("Train data hash mismatch")
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["seed"] != seed or existing["source_sha256"] != source_hash:
            raise RuntimeError("Existing manifest identity mismatch")
        for row in existing["passes"]:
            if sha(directory / row["file"]) != row["sha256"]:
                raise RuntimeError("Existing manifest file hash mismatch")
        return existing
    with np.load(source, allow_pickle=False) as f:
        ids, count = f["ids"], f["count"]
    freq = count / count.sum()
    keep = np.ones_like(freq)
    positive = freq > 0
    keep[positive] = np.minimum(1, np.sqrt(.001 / freq[positive]) + .001 / freq[positive])
    noise = count.astype(np.float64) ** .75
    cdf = np.cumsum(noise / noise.sum())
    cdf[-1] = 1
    manifest = {"seed": seed, "source_sha256": source_hash, "vocab_size": len(count),
                "batch": BATCH, "pairs_per_pass": PAIRS_PER_PASS, "passes": []}
    for epoch in range(PASSES):
        rng = np.random.default_rng([seed, epoch])
        pieces = []
        for w, v in batches(ids, keep, rng):
            neg = np.searchsorted(cdf, rng.random((len(w), 5))).astype(np.int32)
            pieces.append(np.column_stack([w, v, neg]).astype(np.int32))
        pool = np.concatenate(pieces)
        del pieces
        if len(pool) < PAIRS_PER_PASS:
            raise RuntimeError(f"Train pool too short {len(pool)} at pass {epoch+1}")
        selection = np.random.default_rng([seed, epoch, 713]).choice(len(pool), PAIRS_PER_PASS, replace=False)
        selected = pool[selection]
        available = len(pool)
        del pool
        path = directory / f"pass{epoch+1}.npy"
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, selected, allow_pickle=False)
        temp.replace(path)
        center = np.bincount(selected[:, 0], minlength=len(count))
        context = np.bincount(selected[:, 1], minlength=len(count))
        row = {"pass": epoch+1, "file": path.name, "available": available, "pairs": len(selected),
               "sha256": sha(path), "unique_centers": int((center > 0).sum()),
               "unique_contexts": int((context > 0).sum()), "median_center_count": float(np.median(center)),
               "median_context_count": float(np.median(context))}
        frequency_ids = np.flatnonzero(count > 0)
        groups = np.array_split(frequency_ids[np.argsort(count[frequency_ids], kind="stable")], 3)
        row["frequency_strata"] = [{"types": len(g), "center_coverage": float((center[g]>0).mean()),
                                    "context_coverage": float((context[g]>0).mean()),
                                    "center_median": float(np.median(center[g])),
                                    "context_median": float(np.median(context[g]))} for g in groups]
        manifest["passes"].append(row)
        print("MANIFEST", json.dumps(row), flush=True)
        del selected
    atomic_json(manifest_path, manifest)
    commit()
    return manifest


def train(directory, output, arm, seed, commit=lambda: None):
    import jax
    import jax.numpy as jnp
    spins, untied = ARMS[arm]
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest["seed"] != seed or manifest["source_sha256"] != TRAIN_SHA
            or manifest["pairs_per_pass"] != PAIRS_PER_PASS or len(manifest["passes"]) != PASSES):
        raise RuntimeError("Manifest identity mismatch")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "done.json").exists():
        raise RuntimeError("Immutable completed arm")
    start_rows = initial(manifest["vocab_size"], spins, seed)
    init_hash = hashlib.sha256(start_rows.tobytes()).hexdigest()
    bias = jnp.asarray(-math.log(5), dtype=jnp.float32)
    q = jnp.asarray(start_rows)
    k = jnp.asarray(start_rows.copy()) if untied else jnp.zeros((1,), dtype=jnp.float32)
    step = make_step(spins, untied)
    history = []
    total_pairs = 0
    started = time.monotonic()
    checkpoints = []
    def save(name, epoch, pairs):
        host_q, host_k = np.asarray(q), np.asarray(k)
        if not np.isfinite(host_q).all() or not np.isfinite(host_k).all() or not np.isfinite(float(bias)):
            raise RuntimeError("Nonfinite checkpoint")
        path = output / f"{name}.npz"
        temporary = path.with_suffix(".tmp.npz")
        payload = {"fields": host_q, "bias": np.asarray(bias), "lam": couplings(spins),
                   "epoch": epoch, "pairs": pairs}
        if untied:
            payload["context_fields"] = host_k
        np.savez(temporary, **payload)
        temporary.replace(path)
        checkpoints.append({"name": name, "file": path.name, "pairs": pairs, "sha256": sha(path)})
        atomic_json(output / "progress.json", {"history": history, "checkpoints": checkpoints})
        commit()

    for epoch, row in enumerate(manifest["passes"]):
        path = directory / row["file"]
        if sha(path) != row["sha256"]:
            raise RuntimeError("Pair manifest hash mismatch")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.shape != (PAIRS_PER_PASS, 7) or data.dtype != np.int32:
            raise RuntimeError("Pair manifest shape or dtype mismatch")
        rate = np.float32(.08 - .06*epoch/(PASSES-1))
        total = 0.
        timer = time.monotonic()
        for lo in range(0, len(data), BATCH):
            batch = data[lo:lo+BATCH]
            q, k, bias, loss = step(q, k, bias, batch[:,0], batch[:,1:], rate)
            total += float(loss)
            total_pairs += BATCH
            if not math.isfinite(total):
                raise RuntimeError("Nonfinite training loss")
            if total_pairs == ENGINEERING_PAIRS:
                save("engineering", epoch+1, total_pairs)
        entry = {"pass": epoch+1, "pairs": len(data), "loss": total/len(data), "rate": float(rate),
                 "seconds": time.monotonic()-timer, "manifest_sha256": row["sha256"]}
        history.append(entry)
        print("TRAIN", arm, json.dumps(entry), flush=True)
        if epoch == 0:
            save("pass1", epoch+1, total_pairs)
        elif epoch == PASSES-1:
            save("final", epoch+1, total_pairs)
        else:
            atomic_json(output / "progress.json", {"history": history, "checkpoints": checkpoints})
            commit()
    result = {"arm": arm, "spins": spins, "untied": untied, "seed": seed, "pairs": total_pairs,
              "parameter_count": int(manifest["vocab_size"]*layout(spins)[2]*(2 if untied else 1)+1),
              "initial_fields_sha256": init_hash, "train_sha256": TRAIN_SHA,
              "manifest_sha256": sha(directory / "manifest.json"), "history": history,
              "checkpoints": checkpoints, "seconds": time.monotonic()-started,
              "device": jax.devices()[0].device_kind, "jax": jax.__version__}
    atomic_json(output / "done.json", result)
    commit()
    return result


def similarity(rows, anchor_ids, spins):
    """Log Bhattacharyya from Q's visible marginal, same v1 readout."""
    import itertools
    from scipy.special import logsumexp
    blocks, visible, _ = layout(spins)
    h, j, a = unpack(rows, spins)
    states = np.array(list(itertools.product((-1., 1.), repeat=6)), dtype=rows.dtype)
    scores = np.zeros((len(anchor_ids), len(rows)), dtype=np.float64)
    for block in range(blocks):
        weights = h[..., block, :] @ states.T
        selector = j[..., block, :] @ states.T + a[..., block, None]
        weights += np.logaddexp(selector, -selector)
        sqrt = np.exp(.5*(weights-logsumexp(weights, axis=-1, keepdims=True)))
        scores += np.log(np.maximum(sqrt[anchor_ids] @ sqrt.T, 1e-30))
    free = rows[:,visible:spins].astype(np.float64)
    anchor = free[anchor_ids,None,:]
    return scores + (np.logaddexp((anchor+free)/2, -(anchor+free)/2)
                    -.5*np.logaddexp(anchor,-anchor)-.5*np.logaddexp(free,-free)).sum(axis=-1)
