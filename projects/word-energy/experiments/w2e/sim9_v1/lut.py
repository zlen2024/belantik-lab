"""Exact control without a chain: the K = 0 hub mean goes through a fixed host lookup = response of the K = 1.25 chain to equal evidence in every hub (Track F). Nothing is fitted."""
import sim, numpy as np, jax, jax.numpy as jnp; from sim import rw, c, R
M = 32; f0, f1 = rw.field_f(M, 0.), rw.field_f(M, 1.25); x = np.linspace(-6, 6, 1201); gx = np.asarray(rw.marginals(jnp.tile(jnp.asarray(x, jnp.float32)[:, None], (1, M)) + f1, 1.25).mean(1))
def lut_exact(key, h, g, y, K, S):
    p = jax.nn.sigmoid(rw.log_R(h, g, c) + f0).mean(1); P = jnp.interp(jnp.log(p) - jnp.log1p(-p) - f0, jnp.asarray(x, jnp.float32), jnp.asarray(gx, jnp.float32)); a, b, t = jnp.tanh(h), jnp.tanh(g), np.tanh(rw.J); z = 1 + t * a * b; r = (P - y / R)[:, None]
    return -jnp.concatenate([r * ((a + t * b) / z - a), r * ((b + t * a) / z - b)], 1)
sim.EXACT["lut_exact"] = lut_exact
