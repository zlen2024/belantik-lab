import balpool as P, bal, sys, numpy as np, jax, jax.numpy as jnp; from sim import eng
r = np.random.default_rng(1); t = float(np.tanh(1.)); n = 64
with eng.patched(True, True):
    for sd in (.3, 1.):
        h, g = jnp.asarray(r.normal(0, sd, (2, n, 96)), jnp.float32); p = np.asarray(jax.nn.sigmoid(bal.log_R(h, g, t) + bal.lut.f0)); a, b = np.tanh(h), np.tanh(g); z = 1 - (t * a * b) ** 2; d = np.concatenate([2 * t * b * (1 - a * a) / z, 2 * t * a * (1 - b * b) / z], 1); R, S = 512, 2048
        for warm, gap in ((8, 8), (32, 8)):
            c = np.asarray(jax.jit(lambda k: P.hub_counts(k, h, g, R, warm, gap))(jax.random.key(5))) / R; print(sd, "warm", warm, "hub: mean error %+.5f, rms %.4f, binomial noise %.4f" % ((c - p).mean(), ((c - p) ** 2).mean() ** .5, (p * (1 - p) / R).mean() ** .5), flush=True)
        m = np.asarray(jax.jit(lambda k: P.count_diff(k, jax.random.key(8), h, g, S))(jax.random.key(7))) / S; print(sd, "clamped: slope %.4f, rms error %.4f" % ((m * d).sum() / (d * d).sum(), ((m - d) ** 2).mean() ** .5), flush=True)
