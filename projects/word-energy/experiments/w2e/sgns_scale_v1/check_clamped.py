"""Reprogrammed clamped phases in THRML against the closed form, and time of one training step."""
import sys, time, json
import jax, jax.numpy as jnp, numpy as np
import rw
D = int(sys.argv[1]); N = 1536; r = np.random.default_rng(0); h, g = (jnp.asarray(r.normal(0, .6, (N, D)), jnp.float32) for _ in range(2)); T = np.tanh(rw.J)
th, tg = np.tanh(h), np.tanh(g); q = 1 + T * th * tg; out = dict(D=D)
for on, ref in ((True, np.c_[(th + T * tg) / q, (tg + T * th) / q]), (False, np.c_[th, tg])):
    f = jax.jit(lambda k: rw.clamped_moments(k, h, g, on, 32 if on else 1, 512 if on else 128)); m = np.stack([np.asarray(f(jax.random.key(i))) for i in range(6)])
    z = (m.mean(0) - ref) / (m - ref).std() * 6 ** .5
    out["on" if on else "off"] = dict(slope=float((m.mean(0) * ref).sum() / (ref ** 2).sum()), rms_z=float((z ** 2).mean() ** .5), rms_err_one=float(((m - ref) ** 2).mean() ** .5), inflation=float(((m - ref) ** 2).mean() / (1 - ref ** 2).mean() * m.shape[0] ** 0 * (512 if on else 128)))
lab = jnp.tile(jnp.arange(6) == 0, 256).astype(jnp.float32); f = jax.jit(rw.sampled_grad(.5, 4, 3)); jax.block_until_ready(f(jax.random.key(0), h, g, lab)); t = time.time()
for i in range(3): jax.block_until_ready(f(jax.random.key(i), h, g, lab))
out["step_s"] = (time.time() - t) / 3; out["min_per_600k"] = out["step_s"] * 2343 / 60; e = jnp.concatenate(rw.pooled_grad(.5, 4)(None, h, g, lab), 1); q = jnp.concatenate(f(jax.random.key(9), h, g, lab), 1)
out["grad_slope"] = float((q * e).sum() / (e * e).sum()); out["noise_over_signal"] = float((((q - e) ** 2).mean() / (e ** 2).mean()) ** .5); print(json.dumps(out)); open("check_clamped.jsonl", "a").write(json.dumps(out) + "\n")
