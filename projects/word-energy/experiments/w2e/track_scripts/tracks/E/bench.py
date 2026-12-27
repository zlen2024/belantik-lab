"""Back-to-back timing, interleaved, one process. python bench.py D [reps]"""
import sys, time, json; sys.path.insert(0, "../../../.tmp/tracks/E")
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F
D = int(sys.argv[1]); R = int(sys.argv[2]); N = 1536; r = np.random.default_rng(0); h, g = (jnp.asarray(r.normal(0, .6, (N, D)), jnp.float32) for _ in range(2)); M = D // 4
key = lambda i, rng: F._rng(jax.random.key(i), rng); S = float(sys.argv[3]) if len(sys.argv) > 3 else 1.; s = lambda n: int(n * S)
old = dict(on=lambda k: rw.clamped_moments(k, h, g, True, s(32), s(1024)), off=lambda k: rw.clamped_moments(k, h, g, False, 1, s(512)),
           free=lambda k: rw.draw(k, 4, 3, M, .5, h, g, None, s(64), s(128))[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=jnp.float32))
new = lambda b, q: dict(on=lambda k: F.clamped_moments(k, h, g, True, s(32), s(1024), b, q), off=lambda k: F.clamped_moments(k, h, g, False, 0, s(512), b, q), free=lambda k: F.free_hub_mean(k, 4, 3, M, .5, h, g, s(64), s(128), b, q))
def hand(k):
    """NOT THRML: the on phase written directly in JAX with threefry, same update order. Floor for THRML overhead."""
    A = np.arctanh(np.sqrt(np.tanh(1.))); q0 = jnp.exp(-2 * jnp.concatenate([h, g], 1).T); up, dn = np.float32(np.exp(-2 * A)), np.float32(np.exp(2 * A))
    def f(c, k):
        x, n = c; k = jax.random.split(k); z = jnp.where(x, up, dn); a = jax.random.uniform(k[0], (D, N)) * (1 + z[:D] * z[D:]) < 1
        x = jax.random.uniform(k[1], (2 * D, N)) * (1 + q0 * jnp.tile(jnp.where(a, up, dn), (2, 1))) < 1; return (x, n + x), None
    return jax.lax.scan(f, (h[0, 0] < jnp.zeros((2 * D, N)), jnp.zeros((2 * D, N), jnp.int32)), jax.random.split(k, s(1056)))[0][1]
def rngonly(k):
    return jax.lax.scan(lambda c, k: (c + (jax.random.uniform(k, (3 * D, N)) < .3), None), jnp.zeros((3 * D, N), jnp.int32), jax.random.split(k, s(1056)))[0]
V = {"old": (old, "keep"), "vec+threefry": (new(32, "keep"), "keep"), "vec+threefry16": (new(16, "keep"), "keep"), "vec+xoshiro": (new(32, "xoshiro"), "keep")}
H = {"old": (old, "keep"), "vec+xoshiro": V["vec+xoshiro"], "HAND(not THRML)": (dict(on=hand), "keep"), "RNG only": (dict(on=rngonly), "keep")}
for ph, V in (("on", V), ("off", V), ("free", V), ("on", H)):
    f = {}; comp = {}
    for v, (d, rng) in V.items():
        t = time.time(); f[v] = jax.jit(d[ph]); f[v](key(0, rng)).block_until_ready(); comp[v] = round(time.time() - t, 1)
    T = {v: [] for v in V}
    for i in range(R):
        for v in V:
            k = key(i, V[v][1]); t = time.time(); f[v](k).block_until_ready(); T[v].append(time.time() - t)
    m = {v: float(np.median(x)) for v, x in T.items()}
    print(json.dumps(dict(D=D, phase=ph, ms={v: round(x * 1e3, 1) for v, x in m.items()}, ratio={v: round(m["old"] / x, 2) for v, x in m.items()}, first_call_s=comp)), flush=True)
