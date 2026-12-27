"""Fair K comparison of spin hard EM: same table, K varied, context scale and step varied. 60 pairs, 400 contexts each per step 192."""
from rows import *
import itertools; true = true.astype(bool); nP = 100
bal = lambda lab: np.array([(lambda p: max(p, 1 - p))(np.mean([np.mean(lab[(pair == i) & true] == 1), np.mean(lab[(pair == i) & ~true] == 0)])) for i in range(nP)])
sv = {}
for tk in (1.25, 0.):
    Z0 = (n(G[tk] - G[tk].mean(0)) * rn_[tk]).astype(np.float32); I = np.stack([np.random.default_rng(i).permutation(np.flatnonzero(pair == i))[:700] for i in range(NP)])
    for K, sc, lr in [tuple(map(float, x.split(","))) for x in sys.argv[1:]]:
        ZZ = jnp.asarray(Z0[I] * sc); Lp = lambda h, z: L(h[:, :, None], z[:, None], K)
        def step(h, a):
            ky, l = a; z = ZZ[:, jax.random.choice(ky, 700, (128,), replace=False)]; s_ = Lp(h, z); s_ = s_ - s_.mean(-1, keepdims=True); w = jax.nn.one_hot(s_.argmax(1), 2, axis=1); d = jax.grad(lambda h: (Lp(h, z) * w).sum(-1).sum() / 128)(h); return jnp.clip(h + l * d, -2.4, 2.4), None
        run = jax.jit(lambda h, k: jax.lax.scan(step, h, (jax.random.split(k, 200), jnp.linspace(lr, lr * .1, 200)))[0]); o_ = []
        for sd in (0, 1):
            h = np.asarray(run(jax.random.normal(jax.random.key(sd), (NP, 2, 48)) * .3, jax.random.key(10 + sd))); s_ = np.stack([ev(h[pair, k], Z0 * sc, K) for k in (0, 1)], 1); mr = np.stack([s_[pair == i].mean(0) for i in range(NP)]); o_.append(bal((s_ - mr[pair]).argmax(1)))
        sv[(tk, K, sc, lr)] = np.mean(o_, 0); print(f"table K={tk} model K={K} ctx x{sc} lr {lr}: balanced purity {o_[0].mean():.3f} {o_[1].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
np.savez(T4 / f"plan/em2_{os.getpid()}.npz", **{str(k): v for k, v in sv.items()})
