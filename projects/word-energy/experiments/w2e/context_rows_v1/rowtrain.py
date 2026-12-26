"""Train rows with integer increments; the other 5,000 words stay frozen. arm reads: THRML samples only (the unchanged distill rule). arm surr: exact moments + modelled noise, planning only.
job: h (R,48) start, v/y (steps,R,8) word index and integer target 0..8, E (5000,48) int32 fields. Increment of row w = -(hub reads - target) * (count on - count off), LSB 2^-13."""
import time, numpy as np, jax, jax.numpy as jnp, distill as d; from distill import big, eng, rw
LSB, CH = 2. ** -13, 12
def run(j, K, seed, arm="reads", J=1., steps=None, log=print):
    v, y, R = j["v"], j["y"], len(j["h"]); T = steps or len(v); Q = len(v) // CH; S_ = big.S_of(Q); E = jnp.asarray(j["E"], jnp.int32); p = jnp.asarray(np.round(j["h"] / LSB).astype(np.int32)); rw.J = J; rw.field_f(16, K); keys = jax.random.split(jax.random.key(7000 + seed), len(v)); fs = {}; t0 = time.time()
    def make(S):
        def f(p, a):
            vv, yy, k = a; h, g = jnp.repeat(p, 8, 0) * LSB, E[vv.ravel()] * LSB; x = d.sampled(k, h, g, yy.ravel(), K, S) if arm == "reads" else big.surr(k, h, g, yy.ravel() / 8, K, S)[0]; return p + x[:, :48].reshape(R, 8, 48).sum(1), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    with eng.patched(True, True):
        for q in range(-(-T // CH)):
            s = slice(q * CH, min((q + 1) * CH, T)); S = int(S_[q]); p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (jnp.asarray(v[s]), jnp.asarray(y[s]), keys[s])))
            if q % 5 == 0: log(f"  chunk {q + 1}/{Q} S={S} {time.time() - t0:.0f}s", flush=True)
    rw.J = 1.; return np.asarray(p), dict(K=K, J=J, seed=seed, arm=arm, steps=T, rows=R, pairs=T * R * 8, max_field=float(abs(p).max() * LSB), seconds=round(time.time() - t0, 1), device=str(jax.devices()[0]))
