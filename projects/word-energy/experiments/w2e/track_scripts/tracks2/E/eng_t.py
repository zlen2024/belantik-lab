import sys, time; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
import chain as C, eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
from contextlib import nullcontext
D, N = int(sys.argv[1]), 1536; r = np.random.default_rng(0); h, g = (jnp.asarray(r.normal(0, .6, (N, D)), jnp.float32) for _ in "hg"); M = D // 3
ph = dict(on=lambda k: F.clamped_moments(k, h, g, True, 32, 256), off=lambda k: F.clamped_moments(k, h, g, False, 0, 256), free=lambda k: C.hub_probs(k, M, 1., h, g, 32, 128))
V = dict(base=nullcontext, x64=lambda: eng.patched(False, False), x64half=lambda: eng.patched(True, False), x64half_u16=lambda: eng.patched(True, True)); fn = {}
for v, cx in V.items():
    with cx():
        for p, f in ph.items(): fn[p, v] = jax.jit(lambda k, f=f: f(k)); jax.block_until_ready(fn[p, v](jax.random.key(0)))
t = {k: [] for k in fn}
for i in range(7):
    for k, f in fn.items(): a = time.perf_counter(); jax.block_until_ready(f(jax.random.key(i))); t[k].append(time.perf_counter() - a)
for p in ph: print(f"D={D}", p, {v: f"{np.median(t[p, v]) * 1e3:.0f} ms x{np.median(np.array(t[p, 'base']) / t[p, v]):.2f}" for v in V}, flush=True)
T = np.tanh(1.); th, tg = np.tanh(np.asarray(h, float)), np.tanh(np.asarray(g, float)); q = 1 + T * th * tg; ex = dict(on=np.c_[(th + T * tg) / q, (tg + T * th) / q], off=np.c_[th, tg])
for v in ("base", "x64half_u16"):
    for p in ("on", "off"):
        m = np.stack([np.asarray(fn[p, v](jax.random.key(100 + i)), float) for i in range(12)]); z = m.mean(0) - ex[p]; se = m.std(0, ddof=1) / 12 ** .5
        print(v, p, "bias %.1e +- %.1e" % (z.mean(), z.std() / z.size ** .5), "slope %.5f" % ((m.mean(0) * ex[p]).sum() / (ex[p] ** 2).sum()), "noise sd %.4f" % m.std(0, ddof=1).mean())
    m = np.stack([np.asarray(fn["free", v](jax.random.key(200 + i)), float) for i in range(12)]); print(v, "free mean P %.5f +- %.5f sd %.4f" % (m.mean(), m.mean((1, 2)).std(ddof=1) / 12 ** .5, m.std(0, ddof=1).mean()))
