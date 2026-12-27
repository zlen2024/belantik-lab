"""How noisy is the 32-hub mean for one budget (warm 8, 32 reads, gap 8)? Compared at equal score spread: fields scaled so that all gates give the same evidence SD."""
import balpool as P, pool, bal, sys, numpy as np, jax, jax.numpy as jnp; from sim import eng, rw
r = np.random.default_rng(1); n = 256; H0, G0 = r.normal(0, 1, (2, n, 96))
def ev(J, s): h, g = jnp.asarray(H0 * s, jnp.float32), jnp.asarray(G0 * s, jnp.float32); return h, g, (rw.log_R(h, g, 3) if J == 0 else bal.log_R(h, g, float(np.tanh(J))))
with eng.patched(True, True):
    for J in map(float, sys.argv[1:]):
        for want in (.3, .8):
            lo, hi = .01, 6.
            for _ in range(25): m = (lo + hi) / 2; lo, hi = (m, hi) if float(ev(J, m)[2].std()) < want else (lo, m)
            h, g, u = ev(J, m); p = np.asarray(jax.nn.sigmoid(u + bal.lut.f0)); P.J = J
            f = (lambda k: pool.hub_counts(k, h, g, 0., 32, 8, 8)) if J == 0 else (lambda k: P.hub_counts(k, h, g))
            c = np.asarray(jax.vmap(f)(jax.random.split(jax.random.key(3), 6))) / 32; print("old gate" if J == 0 else f"J {J}", f"evidence SD {want}: field SD {m:.2f}, pooled noise {(c.mean(2) - p.mean(1)).std():.4f} (independent reads {(p * (1 - p)).mean() ** .5 / 32:.4f}), bias {(c.mean() - p.mean()):+.4f}", flush=True)
