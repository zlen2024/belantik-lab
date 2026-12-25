"""THRML block sampler against enumeration, and the sampled gradient against the exact one, for D = 8 and 64."""
import itertools, json, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import blocks as B
HERE = Path(__file__).resolve().parent; out = {}
rng = np.random.default_rng(0)
for c in (1, 4):
    # exact score against brute force
    n = 2 * c; S = np.array(list(itertools.product((-1., 1.), repeat=n))); E = B.edges(c)
    field = rng.normal(0, .5, n); rim = rng.normal(0, .3, n)
    def lz(on):
        w = [B.J * on] * c + ([] if c == 1 else list(rim))
        return np.log(np.exp(S @ field + sum(wk * S[:, u] * S[:, v] for (u, v), wk in zip(E, w))).sum())
    brute = lz(1) - lz(0) - c * np.log(np.cosh(B.J))
    hh = jnp.asarray(np.r_[field[:c], rim[:c]] if c > 1 else field[:1]); gg = jnp.asarray(np.r_[field[c:], rim[c:]] if c > 1 else field[1:])
    out[f"score_err_c{c}"] = float(abs(B.block_score(hh, gg, c) - brute))
    smp = B.BlockSampler(c); chains = 4000
    for on in (True, False):
        x = jax.jit(jax.vmap(lambda k: smp.draw(k, jnp.asarray(field, jnp.float32), jnp.asarray(rim, jnp.float32), on, 50, 50)))(jax.random.split(jax.random.key(int(on) + 2 * c), chains))
        x = 2. * np.asarray(x, float) - 1; w = [B.J * on] * c + ([] if c == 1 else list(rim))
        p = np.exp(S @ field + sum(wk * S[:, u] * S[:, v] for (u, v), wk in zip(E, w))); p /= p.sum()
        obs = lambda s: np.concatenate([s] + [s[..., [u]] * s[..., [v]] for u, v in E], -1)
        m = obs(x).mean(1); z = (m.mean(0) - p @ obs(S)) / (m.std(0) / chains ** .5 + 1e-12)
        out[f"thrml_c{c}_on{int(on)}"] = dict(max_abs_err=float(abs(m.mean(0) - p @ obs(S)).max()), max_z=float(abs(z).max()))
for c, D, n in ((1, 8, 12), (1, 64, 6), (4, 8, 12), (4, 64, 4)):
    N = 1536 if D == 8 else 384; lab = np.arange(N) % 6 == 0
    def rows(base):
        f = base
        return np.concatenate([f, rng.normal(0, .25, (N, D))], 1) if c > 1 else f
    h = rng.normal(0, .7, (N, D)); g = np.where(lab[:, None], 1, -.5) * h * .6 + rng.normal(0, .5, (N, D))
    h, g, lab = jnp.asarray(rows(h), jnp.float32), jnp.asarray(rows(g), jnp.float32), jnp.asarray(lab)
    ex = np.concatenate(B.exact_grad(c)(None, h, g, lab), 1); f = jax.jit(B.sampled_grad(c)); f(jax.random.key(0), h, g, lab)
    acc = v = 0; t = time.time()
    for i in range(n):
        q = np.concatenate(f(jax.random.key(10 + i), h, g, lab), 1); acc = acc + q; v += ((q - ex) ** 2).mean() / n
    out[f"grad_c{c}_D{D}"] = dict(slope=float((acc / n * ex).sum() / (ex ** 2).sum()), se=float((v / n / ex.size / (ex ** 2).mean()) ** .5), noise_rms=float(v ** .5), exact_rms=float((ex ** 2).mean() ** .5), pairs_per_s=N * n / (time.time() - t))
    print(c, D, out[f"grad_c{c}_D{D}"], flush=True)
(HERE / "check_blocks.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if not k.startswith("grad")}))
