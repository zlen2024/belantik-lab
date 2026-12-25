"""Lighter engine for rw_fast: smaller RNG state and counters. Same THRML program, couplings, order and conditional.
 rng "x64": xoroshiro64** (8 B a lane instead of 16); half=True: one 32-bit draw serves two chains (16-bit uniforms, rounding <= 2^-17);
 counters uint16 (S < 65536). use: with patched(): F.clamped_moments / C.hub_probs as usual."""
import contextlib
import rw_fast as F, jax, jax.numpy as jnp, equinox as eqx, numpy as np
from thrml.conditional_samplers import AbstractConditionalSampler
OPT = dict(half=True, u16=True)

def x64(s):
    a, b = s; r = F._rotl(a * np.uint32(0x9E3779BB), 5) * np.uint32(5); b = b ^ a; return r, (F._rotl(a, 26) ^ b ^ (b << 9), F._rotl(b, 13))

class Odds64(F.OddsGibbs):
    half: bool = eqx.field(static=True, default=True)
    def sample(self, key, interactions, active_flags, states, st, output_sd):
        q = self.odds(interactions, active_flags, states); b, st = x64(st)
        if self.half: u = (jnp.concatenate([b >> 16, b & 0xFFFF], 1).astype(q.dtype) + .5) * 2. ** -16
        else: u = (b >> 8).astype(q.dtype) * 2. ** -24
        return u * (1 + q) < 1, st

class Count16(F.Count):
    def init(self): return [jnp.zeros(s, jnp.uint16) for s in self.shapes]
    def __call__(self, program, sf, sc, carry, it): return [c + sf[i].astype(jnp.uint16) for c, i in zip(carry, self.which)], None

_g = F.OddsGibbs
def make(bits, seed=None):
    if seed is None or isinstance(seed, bool): return _g(bits, seed)
    N = seed[0].shape[1]; h = OPT["half"]; assert not h or N % 2 == 0
    return Odds64(bits, tuple(x[:, :N // 2] if h else x for x in seed[:2]), h)

@contextlib.contextmanager
def patched(half=True, u16=True):
    OPT.update(half=half, u16=u16); o = F.OddsGibbs, F.Count; F.OddsGibbs = make; F.Count = Count16 if u16 else o[1]
    try: yield
    finally: F.OddsGibbs, F.Count = o
