"""python train.py --arm {w2v,wheel} --D 8 --lr .4 --seed 0 [--sampled] [--shuffle] [--own-error] [--J 0] [--K 0]

All arms: same FIT pairs, negatives, batch, number of updates and lr schedule for a given seed and D."""
import argparse, hashlib, json, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import blocks as B, rw
HERE = Path(__file__).resolve().parent; RUNS = HERE / "runs"; K_NEG, BATCH, V, C, L = 5, 256, 1000, 4, 3


def init(seed, D):
    return np.random.default_rng([seed, 1]).normal(0, .1, (2, V, D)).astype(np.float32)


def train(arm, D, lr, seed, K=.5, positives=600_000, sampled=False, shuffle=False, shared=True, J=1., verbose=False):
    """arm: w2v | wheel. J=0 is the coupling-off control; shared=False gives every wheel its own error."""
    z = np.load(RUNS / "data.npz"); fit, noise = z["fit_pairs"], z["noise"]; steps = positives // BATCH; r = np.random.default_rng([seed, 2])
    pos = fit[r.integers(0, len(fit), (steps, BATCH))]; neg = r.choice(V, (steps, BATCH, K_NEG), p=noise)
    if shuffle:            # control: contexts of the positives are re-drawn independently of the centre word
        pos = pos.copy(); pos[..., 1] = fit[r.integers(0, len(fit), (steps, BATCH)), 1]
    w = np.repeat(pos[..., :1], K_NEG + 1, 2).reshape(steps, -1).astype(np.int32); ctx = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32)
    label = jnp.tile(jnp.arange(K_NEG + 1) == 0, BATCH).astype(jnp.float32); lrs = lr * (1 - np.arange(steps) / steps).clip(1e-3)
    if arm == "w2v":
        grad = B.w2v_grad(B.OFFSET)
    else:
        rw.J = J; rw.field_f(D // C, K)
        grad = rw.sampled_grad(K, C, L) if sampled else (rw.pooled_grad(K, C) if shared else rw.own_grad(K, C))

    def step(p, x):
        w_, c_, lr_, k = x; dh, dg = grad(k, p[0][w_], p[1][c_], label)
        return (p[0].at[w_].add(-lr_ * dh), p[1].at[c_].add(-lr_ * dg)), None
    chunk = jax.jit(lambda p, x: jax.lax.scan(step, p, x)[0])
    p = tuple(jnp.asarray(x) for x in init(seed, D)); keys = jax.random.split(jax.random.key(1000 + seed), steps); n = max(steps // 20, 1); t = time.time()
    for a in range(0, steps, n):
        s = slice(a, min(a + n, steps)); p = jax.block_until_ready(chunk(p, (w[s], ctx[s], jnp.asarray(lrs[s], jnp.float32), keys[s])))
        if verbose:
            print(f"{arm} D={D} seed={seed} {s.stop}/{steps} {time.time() - t:.0f}s", flush=True)
    return np.stack([np.asarray(x) for x in p]), dict(arm=arm, D=D, K=K, J=J if arm == "wheel" else None, lr=lr, seed=seed, positives=steps * BATCH, updates=steps,
                                                      sampled=sampled, shuffle=shuffle, shared=shared, seconds=time.time() - t)


def name(a):
    return f"{a['arm']}_D{a['D']}_s{a['seed']}" + (f"_K{a['K']}_J{a['J']}" if a["arm"] == "wheel" else "") + ("_sampled" if a["sampled"] else "") + ("_shuf" if a["shuffle"] else "") + ("" if a["shared"] else "_own")


def save(emb, info, tag=""):
    f = RUNS / f"{name(info)}_lr{info['lr']}{tag}.npz"; assert not f.exists(), f"{f} exists; not overwriting"
    np.savez(f, emb=emb); info["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); f.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm"); p.add_argument("--D", type=int, default=8); p.add_argument("--lr", type=float); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=float, default=.5); p.add_argument("--J", type=float, default=1.); p.add_argument("--positives", type=int, default=600_000)
    p.add_argument("--sampled", action="store_true"); p.add_argument("--shuffle", action="store_true"); p.add_argument("--own-error", action="store_true"); a = p.parse_args()
    emb, info = train(a.arm, a.D, a.lr, a.seed, a.K, a.positives, a.sampled, a.shuffle, not a.own_error, a.J, True); print("saved", save(emb, info).name, info["seconds"])
