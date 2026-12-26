"""Host lookup fed by REAL THRML counts (sim9_v3): no chain, K = 0. Same integer rule and unit as pool.py:
increment = -(LUT[count] - 32 y) * (count_on - count_off).
count = number of hub reads equal to +1 over 32 hubs x 32 reads (0..1024); LUT is one fixed integer table (0..256) = the response of the K = 1.25 chain
to equal evidence in every hub (same curve as lut.py, nothing is fitted). Hub counts and the two clamped counts use separate chains and keys. No formula moment of a pair is used."""
import pool, numpy as np, jax, jax.numpy as jnp; from sim import rw
M, READS, WARM, GAP = 32, 32, 8, 8                                  # 8 + 31 x 8 = 256 sweeps
def table(reads=READS):
    n = M * reads; f0, f1 = rw.field_f(M, 0.), rw.field_f(M, 1.25); x = np.linspace(-6, 6, 1201); gx = np.asarray(rw.marginals(jnp.tile(jnp.asarray(x, jnp.float32)[:, None], (1, M)) + f1, 1.25).mean(1))
    p = np.clip(np.arange(n + 1) / n, .5 / n, 1 - .5 / n); return np.round(8 * M * np.interp(np.log(p) - np.log1p(-p) - f0, x, gx)).astype(np.int32)
LUT = table()
def parts(key, h, g, y, K, S):
    assert K == 0 and h.shape[1] == 96; k = jax.random.split(key, 3); n = pool.hub_counts(k[2], h, g, 0., READS, WARM, GAP).sum(1)
    return (jnp.asarray(LUT)[n] - M * y.astype(jnp.int32))[:, None], pool.count_diff(k[0], k[1], h, g, S), n
def sampled(key, h, g, y, K, S): r, d, _ = parts(key, h, g, y, K, S); return -r * d
