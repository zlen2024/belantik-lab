"""Does THRML reproduce the landscape computed by formula? One word's graph alone (context fields 0), 256 words, first sampled seed. Also exports the embedding."""
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "landscape_v1")]
from landscape import *; import distill as d, arms, json; H = Path(__file__).resolve().parent
c = arms.SAMPLED[0]; p = np.load(H / f"runs/{arms.name(c)}.npy"); E = d.fields(p, c); q = np.random.default_rng(3).choice(5000, 256, replace=False); h = jnp.asarray(E[q]); K, M = 1.25, 16; f = rw.field_f(M, K); T = np.random.default_rng(4).choice([-1., 1.], (6, 48)).astype(np.float32)
P = np.asarray(rw.marginals(jnp.full((256, M), f), K)); m = np.tanh(rw.J) * np.tanh(np.asarray(h)) * np.repeat(P, 3, 1)
with eng.patched(True, True): x = np.asarray(jax.jit(lambda k, h: samples(k, h, n=8192))(jax.random.key(1), h))
x = x if x.shape[0] == 256 else x.T; t = 2 * x[:, :48] - 1; o = dict(words=256, sweeps=8192, slope=float(np.polyfit(m.ravel(), t.ravel(), 1)[0]), corr=float(np.corrcoef(m.ravel(), t.ravel())[0, 1]), hub=[float(x[:, 48:].mean()), float(P.mean())]); print(o)
(H / "verify.json").write_text(json.dumps(o, indent=1)); w = np.load(H / "runs/teacher.npz")["words"][:5000]
np.savez_compressed(H / "runs/word_energy_embedding_v1.npz", words=w, fields=p, lsb_exponent=-13, J=1., K=K, hub_field=f, note="E_w(t): see landscape_v1/landscape.py")
