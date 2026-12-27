"""THRML check of the direct-edge clamped phase against the closed form and the mediator; gradient noise; step time."""
import sys, json, time; sys.path.insert(0, "../../../.tmp/tracks/A")
import jax, jax.numpy as jnp, numpy as np, rw, rw_dir as Rd, os
D, N = int(sys.argv[1]), 384; r = np.random.default_rng(0); sd = float(sys.argv[2])
h, g = (jnp.asarray(r.normal(0, sd, (N, D)), jnp.float32) for _ in range(2)); h = jnp.repeat(h[::6], 6, 0); src = sys.argv[4] if len(sys.argv) > 4 else "rawak"
if src != "rawak":        # trained embedding, real FIT pairs and noise negatives
    em = np.load(src); em = em["emb"] if src.endswith("npz") else em; z = np.load("../sgns_spin_v1/runs/data.npz"); fp = z["fit_pairs"][r.integers(0, len(z["fit_pairs"]), N // 6)]; ng = r.choice(1000, (N // 6, 5), p=z["noise"])
    h = jnp.asarray(em[0][np.repeat(fp[:, 0], 6)]); g = jnp.asarray(em[1][np.concatenate([fp[:, 1:], ng], 1).ravel()])
T = np.tanh(1.); th, tg = np.tanh(h), np.tanh(g); q = 1 + T * th * tg
out = dict(D=D, field_sd=sd, sumber=src, cfg=sys.argv[3])
# site check: the edges used must exist in the placed graph; s,t one colour and a,b the other
nm, E, _, col, _ = rw.graph(4, 3, D // 4, .5); ix = {n: i for i, n in enumerate(nm)}; es = {frozenset(map(int, e)) for e in E}
out["edges_exist"] = all(frozenset((ix[f"{u}{d}"], ix[f"{v}{d}"])) in es for d in range(D) for u, v in ("sa", "tb")); out["colour_ok"] = all(col[ix[f"s{d}"]] == col[ix[f"t{d}"]] != col[ix[f"a{d}"]] == col[ix[f"b{d}"]] for d in range(D))
ref = np.c_[(th + T * tg) / q, (tg + T * th) / q]; sw = 256
for nme, fn in (("direct2", lambda k: jnp.concatenate(Rd.moments(k, h, g, 1., 16, sw), 1)), ("mediator", lambda k: rw.clamped_moments(k, h, g, True, 32, sw))):
    f = jax.jit(fn); m = np.stack([np.asarray(f(jax.random.key(i))) for i in range(12)])
    z = (m.mean(0) - ref) / (m.std(0, ddof=1).mean() / 12 ** .5)
    out[nme] = dict(slope=round(float((m.mean(0) * ref).sum() / (ref ** 2).sum()), 4), bias=round(float((m.mean(0) - ref).mean()), 5), var_x_sweeps_over_iid=round(float(((m - ref) ** 2).mean() / (1 - ref ** 2).mean() * sw), 3))
lab = jnp.tile(jnp.arange(6) == 0, N // 6).astype(jnp.float32); e = jnp.concatenate(rw.pooled_grad(.5, 4)(None, h, g, lab), 1)
for nme, gf in (("lama_1024_512_128", rw.sampled_grad(.5, 4, 3, 1024, 512, 128)), ("A", Rd.sampled_grad(.5, 4, 3, **json.loads(sys.argv[3])))):
    f = jax.jit(gf); jax.block_until_ready(f(jax.random.key(0), h, g, lab)); t = time.time(); G = np.stack([np.asarray(jnp.concatenate(f(jax.random.key(i), h, g, lab), 1)) for i in range(8)]); dt = (time.time() - t) / 8
    out[nme] = dict(slope=round(float((G.mean(0) * e).sum() / (e * e).sum()), 4), noise_var_over_signal=round(float(((G - e) ** 2).mean() / (e ** 2).mean()), 3), step_s_N384=round(dt, 3))
print(json.dumps(out)); open("../../../.tmp/tracks/A/check.jsonl", "a").write(json.dumps(out) + "\n")
