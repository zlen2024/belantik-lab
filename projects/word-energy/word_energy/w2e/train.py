"""SGNS-style training of Word2Energy arms with deterministic checkpoint/resume (no duplicated steps)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from word_energy.w2e import data as wdata
from word_energy.w2e import model as M

BATCH = 512
CLIP = 5.0


def make_loss(arm: str, offset: np.ndarray):
    off = jnp.asarray(offset)

    def loss_fn(p, w, v, neg):
        pos = M.pair_g(arm, p, w, v) + p["b"] + off[v]
        n = M.pair_g(arm, p, jnp.broadcast_to(w[:, None], neg.shape), neg) + p["b"] + off[neg]
        return jnp.mean(jax.nn.softplus(-pos) + jnp.sum(jax.nn.softplus(n), axis=1))

    return loss_fn


def offset_from(arrays) -> np.ndarray:
    return np.log(arrays["f_pair"] / arrays["nu"])


def save_ckpt(path: Path, p, opt_state, epoch: int, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_p = {f"p/{k}": np.asarray(v) for k, v in p.items()}
    leaves = jax.tree_util.tree_leaves(opt_state)
    flat_o = {f"o/{i}": np.asarray(x) for i, x in enumerate(leaves)}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, epoch=np.asarray(epoch), meta=np.asarray(json.dumps(meta)), **flat_p, **flat_o)
    tmp.replace(path)


def load_ckpt(path: Path, p_template, opt_template):
    with np.load(path, allow_pickle=False) as z:
        p = {k: jnp.asarray(z[f"p/{k}"]) for k in p_template}
        leaves, treedef = jax.tree_util.tree_flatten(opt_template)
        new = [jnp.asarray(z[f"o/{i}"]).astype(l.dtype) for i, l in enumerate(leaves)]
        return p, jax.tree_util.tree_unflatten(treedef, new), int(z["epoch"]), json.loads(str(z["meta"]))


def train(arm: str, arrays, seed: int, epochs: int, lr: float, ckpt: Path | None = None, R: int = 5,
          stop_after_epoch: int | None = None, log=print, *, on_checkpoint=None):
    pairs = arrays["train_pairs"]
    V = len(arrays["f_pair"])
    p = M.init_params(arm, V, seed)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(lr))
    opt_state = opt.init(p)
    start, history = 0, []
    if ckpt is not None and ckpt.exists():
        p, opt_state, start, meta = load_ckpt(ckpt, p, opt_state)
        history = meta.get("history", [])
        if meta.get("arm") != arm or meta.get("seed") != seed or meta.get("lr") != lr:
            raise ValueError("checkpoint does not match requested run")
    loss_fn = make_loss(arm, offset_from(arrays))

    @jax.jit
    def step(p, opt_state, w, v, neg):
        loss, g = jax.value_and_grad(loss_fn)(p, w, v, neg)
        upd, opt_state = opt.update(g, opt_state, p)
        return optax.apply_updates(p, upd), opt_state, loss

    L = arrays.get("epoch_len")  # optional: epoch e uses pairs[e*L:(e+1)*L] (fresh pairs each epoch; large-corpus runs)
    n = len(pairs) if L is None else int(L)
    t0 = time.perf_counter()
    for epoch in range(start, epochs):
        if L is not None:
            pairs = arrays["train_pairs"][epoch * n:(epoch + 1) * n]
        order = np.random.default_rng([seed, 104729, epoch]).permutation(n)
        noise = wdata.noise_for_epoch(arrays["nu"], n, R, seed, epoch)
        losses = []
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            if len(idx) < BATCH:  # drop ragged tail so shapes stay static (frozen rule)
                continue
            w, v = jnp.asarray(pairs[idx, 0]), jnp.asarray(pairs[idx, 1])
            p, opt_state, loss = step(p, opt_state, w, v, jnp.asarray(noise[idx]))
            losses.append(float(loss))
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})
        log(f"[{arm} seed{seed}] epoch {epoch + 1}/{epochs} loss {history[-1]['train_loss']:.5f} ({time.perf_counter() - t0:.0f}s)")
        if ckpt is not None:
            save_ckpt(ckpt, p, opt_state, epoch + 1, {"arm": arm, "seed": seed, "lr": lr, "history": history})
            if on_checkpoint is not None:
                on_checkpoint()
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            break
    return p, history, time.perf_counter() - t0
