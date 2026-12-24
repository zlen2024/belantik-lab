"""Train one arm from random numbers. python train.py --arm {w2v,exact,sampled} --J .5 --lr .1 --seed 0 [--positives N] [--estimator split]

All arms share init, pairs, negatives, batch, number of updates and learning-rate schedule for a given seed; only grad_fn differs."""
import argparse, hashlib, json, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import spin_sgns as M
from data import OUT, V
HERE = Path(__file__).resolve().parent; D, K, B = 8, 5, 256
SCHEDULE = (16, 32, 16, 32)      # warmup/samples with y clamped, warmup/samples with y free


def init(seed):
    return np.random.default_rng([seed, 1]).normal(0, .1, (2, V, D)).astype(np.float32)


def train(arm, J, lr, seed, positives, estimator="split", schedule=SCHEDULE, verbose=False):
    z = np.load(OUT); fit, noise = z["fit_pairs"], z["noise"]; steps = positives // B; r = np.random.default_rng([seed, 2])
    pos = fit[r.integers(0, len(fit), (steps, B))]; neg = r.choice(V, (steps, B, K), p=noise)
    w = np.repeat(pos[..., :1], K + 1, 2).reshape(steps, -1).astype(np.int32); c = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1).astype(np.int32)
    label = jnp.tile(jnp.arange(K + 1) == 0, B); lrs = lr * (1 - np.arange(steps) / steps).clip(1e-3); keys = jax.random.split(jax.random.key(1000 + seed), steps)
    if arm == "sampled":
        graph = M.PairGraph(D, J); grad = M.sampled_pair_grad(graph, *schedule, estimator)
    else:
        grad = M.exact_pair_grad(J) if arm == "exact" else M.w2v_pair_grad()

    def step(p, x):
        w, c, lr, k = x; dh, dg = grad(k, p[0][w], p[1][c], label)
        return (p[0].at[w].add(-lr * dh), p[1].at[c].add(-lr * dg)), None
    chunk = jax.jit(lambda p, x: jax.lax.scan(step, p, x)[0]); p = tuple(jnp.asarray(init(seed))); log = []; t = time.time()
    diag = jax.jit(lambda k, h, g: (jnp.concatenate(grad(k, h, g, label), 1), jnp.concatenate(M.exact_pair_grad(J)(k, h, g, label), 1)))
    n = max(steps // 10, 1)
    for a in range(0, steps, n):
        if arm == "sampled" and J:   # diagnostic only: the exact gradient is compared here and never enters an update
            q, e = diag(jax.random.key(a), p[0][w[a]], p[1][c[a]]); log.append(dict(step=a, exact_rms=float((e ** 2).mean() ** .5), noise_rms=float(((q - e) ** 2).mean() ** .5), slope=float((q * e).sum() / (e ** 2).sum())))
        s = slice(a, min(a + n, steps)); p = jax.block_until_ready(chunk(p, (w[s], c[s], jnp.asarray(lrs[s], jnp.float32), keys[s])))
        if verbose: print(f"{arm} J={J} seed={seed} {s.stop}/{steps} {time.time() - t:.0f}s |h|rms={float((p[0] ** 2).mean() ** .5):.3f}", log[-1] if log else "", flush=True)
    return np.stack([np.asarray(x) for x in p]), dict(arm=arm, J=J, lr=lr, seed=seed, positives=steps * B, updates=steps, estimator=estimator if arm == "sampled" else None, schedule=schedule if arm == "sampled" else None, seconds=time.time() - t, gradient_log=log)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--arm"); a.add_argument("--J", type=float, default=.5); a.add_argument("--lr", type=float); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--positives", type=int, default=600_000); a.add_argument("--estimator", default="split"); a.add_argument("--samples", type=int, default=32); a.add_argument("--tag", default=""); a = a.parse_args()
    emb, info = train(a.arm, a.J, a.lr, a.seed, a.positives, a.estimator, (16, a.samples, 16, a.samples), True)
    name = f"{a.arm}_J{a.J:g}_s{a.seed}{a.tag}"; f = HERE / "runs" / f"{name}.npz"
    if f.exists(): raise SystemExit(f"{f} exists; not overwriting")
    np.savez(f, emb=emb); info["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); (HERE / "runs" / f"{name}.json").write_text(json.dumps(info, indent=1)); print("saved", name, info["seconds"])
