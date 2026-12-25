"""Report only (not a gate), after TEST: AUC when the score is the THRML hub-spin count instead of the closed form. 20,000 random TEST pairs,
one negative each, seed 0 of the sampled arm. python hub_score.py"""
import json
import jax, jax.numpy as jnp, numpy as np
import rw, rw_fast as F, pick
assert __import__("pathlib").Path("test_result.json").exists(), "gates first"
z = np.load("runs/data.npz"); ch = json.load(open("lr_choice.json")); T = pick.table(); i = np.random.default_rng(11).choice(len(z["test_pairs"]), 20_000, replace=False); p, n = z["test_pairs"][i], z["test_neg"][i, 0]; out = {}
for D in (8, 32):
    t = f"sampled_D{D}_K0.5_J1.0"; e = pick.emb(T[t][ch[t]["lr"]][0]); auc = lambda a, b: float(((a > b) + .5 * (a == b)).mean() - .5); B = 2000
    ex = [np.asarray(rw.readout(jnp.asarray(e[0][p[:, 0]]), jnp.asarray(e[1][c]), .5, 4)) for c in (p[:, 1], n)]; r = dict(exact=auc(*ex))
    for S in (128, 1024):
        f = jax.jit(lambda k, h, g: F.free_hub_mean(k, 4, 3, D // 4, .5, h, g, 64, S)); sc = []
        for j, c in enumerate((p[:, 1], n)):
            sc.append(np.concatenate([np.asarray(f(jax.random.key(1000 * S + 100 * j + a), jnp.asarray(e[0][p[a * B:(a + 1) * B, 0]]), jnp.asarray(e[1][c[a * B:(a + 1) * B]]))) for a in range(10)]))
        r[f"hub_count_{S}"] = auc(*sc)
    out[f"D{D}"] = r; print(D, r, flush=True)
json.dump(out, open("hub_score.json", "w"), indent=1)
