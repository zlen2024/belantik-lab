"""POST HOC, DEV only: why did Step 1 miss its margin? Does not touch TEST and does not change the verdict.
python diagnose.py scale | curve | coupling | offset"""
import json, sys, time
import jax, jax.numpy as jnp, numpy as np
import spin_sgns as M
from data import OUT, V
from evaluate import evaluate
from train import B, D, HERE, K
z = np.load(OUT); FIT = jnp.asarray(z["fit_pairs"]); CDF = jnp.asarray(np.cumsum(z["noise"]), jnp.float32); LAB = jnp.tile(jnp.arange(K + 1) == 0, B)


def offset_grad(arm, J, off):
    """Exact gradient when the score carries a constant offset (a fixed extra field off/2 on y)."""
    sc = (lambda h, g: (h * g).sum(-1)) if arm == "w2v" else (lambda h, g: M.score(h, g, J))
    return lambda k, h, g, l: jax.grad(lambda h, g: jax.nn.softplus(-jnp.where(l, 1., -1.) * (sc(h, g) + off)).sum(), (0, 1))(h, g)


def fit(arm, J, lr, seed, positives, sigma=.1, off=0.):
    """Same recipe as train.py, but pairs are drawn inside the loop so long runs fit in memory."""
    steps = positives // B; grad = M.w2v_pair_grad() if arm == "w2v" else M.exact_pair_grad(J)
    grad = offset_grad(arm, J, off) if off else grad
    def step(p, i):
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(seed), i)); a = FIT[jax.random.randint(k1, (B,), 0, len(FIT))]
        n = jnp.minimum(jnp.searchsorted(CDF, jax.random.uniform(k2, (B, K))), V - 1); w = jnp.repeat(a[:, 0], K + 1); c = jnp.concatenate([a[:, 1:], n], 1).ravel()
        dh, dg = grad(None, p[0][w], p[1][c], LAB); e = lr * (1 - i / steps); return (p[0].at[w].add(-e * dh), p[1].at[c].add(-e * dg)), None
    p = tuple(jnp.asarray(np.random.default_rng([seed, 1]).normal(0, sigma, (2, V, D)), jnp.float32))
    e = np.stack([np.asarray(x) for x in jax.jit(lambda p: jax.lax.scan(step, p, jnp.arange(steps))[0])(p)]); r = evaluate(e, None if arm == "w2v" else J, "dev")
    return dict(gain=r["auc"] - .5 if np.isfinite(e).all() else None, loss=r["loss"], h_rms=float((e[0] ** 2).mean() ** .5), h_max=float(abs(e).max()), saturated=float((abs(np.tanh(e)) > .9).mean()), pos_score_p99=float(np.percentile(__import__("evaluate").scores(e, z["dev_pairs"][:, 0], z["dev_pairs"][:, 1], None if arm == "w2v" else J), 99)))


def show(tag, **k):
    r = [fit(seed=s, **k) for s in (0, 1, 2)]; g = [x["gain"] for x in r]; o = dict(tag=tag, **k, gain=None if None in g else float(np.mean(g)), gains=g, loss=float(np.mean([x["loss"] for x in r])), h_rms=r[0]["h_rms"], h_max=r[0]["h_max"], saturated=r[0]["saturated"], pos_score_p99=r[0]["pos_score_p99"])
    print(json.dumps(o), flush=True); return o


if __name__ == "__main__":
    np.seterr(all="ignore"); T = float(np.tanh(.5)); out = []; N = 600_000
    if sys.argv[1] == "scale":
        out += [show("frozen", arm="w2v", J=.5, lr=.2, positives=N), show("frozen", arm="exact", J=.5, lr=.4, positives=N)]
        out += [show("w2v given the Ising scale", arm="w2v", J=.5, lr=.4 * T, positives=N, sigma=.1 * T ** .5), show("Ising given the w2v scale", arm="exact", J=.5, lr=.2 / T, positives=N, sigma=.1 / T ** .5)]
        out += [show("Ising J=1, w2v scale", arm="exact", J=1., lr=.2 / float(np.tanh(1)), positives=N, sigma=.1 / float(np.tanh(1)) ** .5)]
    elif sys.argv[1] == "coupling":
        for n, g in ((N, (.2, .4)), (9_600_000, (.05, .1, .2))):
            out += [show("coupling", arm="w2v", J=.5, lr=g[0] if n == N else .05, positives=n)]
            out += [show("coupling", arm="exact", J=J, lr=x, positives=n) for J in (.25, .5, 1., 2.) for x in g]
    elif sys.argv[1] == "offset":        # 'loss' is not comparable here: evaluate() scores without the offset
        for n, gw, gi in ((N, (.1, .2), (.4, .8)), (2_400_000, (.05, .1), (.2, .4))):
            out += [show("offset -log5", arm="w2v", J=.5, lr=x, positives=n, off=-float(np.log(5))) for x in gw]
            out += [show("offset -log5", arm="exact", J=J, lr=x, positives=n, off=-float(np.log(5))) for J in (.5, 1.) for x in gi]
    else:
        for n in (2_400_000, 9_600_000):
            out += [show("curve", arm="w2v", J=.5, lr=x, positives=n) for x in (.05, .1, .2)] + [show("curve", arm="exact", J=.5, lr=x, positives=n) for x in (.1, .2, .4)]
    (HERE / f"diagnose_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))
