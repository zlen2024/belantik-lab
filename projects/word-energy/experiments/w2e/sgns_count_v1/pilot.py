"""Exploratory pilot on the OLD v1 DEV: one seed, D=24, V=1000, 2.4M positives. python pilot.py onebit | ref | score"""
import os, sys, json, onebit as O, chain as C, rw, jax.numpy as jnp, numpy as np
X = O.H.parent; z = np.load(X / "sgns_scale_v1/runs/data.npz"); R = O.H / "runs"; R.mkdir(exist_ok=True); w = sys.argv[1]
if w == "onebit":
    f = R / "pilot_onebit_D24_K1_s0.npz"; assert not f.exists(); q = R / "pilot_part.npz"; t = R / "pilot_tmp.npz"; rs = None
    if q.exists(): u = np.load(q); rs = (u["emb"], int(u["step"])); u.close()
    def save(e, a): np.savez(t, emb=e, step=a); os.replace(t, q)
    e, i = O.train(z["fit_pairs"], z["noise"], [0], 24, save=save, resume=rs); np.savez_compressed(f, emb=e); f.with_suffix(".json").write_text(json.dumps(i, indent=1)); print(i)
if w == "ref":
    for arm, lrs in (("own", (.125, .2)), ("w2v", (.05, .07, .1, .14))):
        f = R / f"pilot_{arm}_D24_s0.npz"; e, i = C.train(z["fit_pairs"], z["noise"], [(0, l) for l in lrs], 24, arm, positives=2_400_000); np.savez_compressed(f, emb=e, lrs=np.array(lrs)); print(arm, round(i["seconds"]), "s", flush=True)
if w == "score":
    v = np.load(X / "sgns_spin_v1/runs/data.npz"); p, n = v["dev_pairs"], v["dev_neg"]; out = {}
    def gain(e, arm):
        e = jnp.asarray(e, jnp.float32); s = lambda a, b: np.asarray((e[0][a] * e[1][b]).sum(1) if arm == "w2v" else rw.marginals(rw.log_R(e[0][a], e[1][b], 3) + rw.field_f(e.shape[-1] // 3, 1.), 1.).mean(1)); q = s(p[:, 0], p[:, 1]); t = [s(p[:, 0], n[:, j]) for j in range(n.shape[1])]; return float(np.mean([(q > a) + .5 * (q == a) for a in t]) - .5)
    for arm in ("w2v", "own"):
        f = np.load(R / f"pilot_{arm}_D24_s0.npz"); out[arm] = {float(l): round(gain(e, arm), 4) for l, e in zip(f["lrs"], f["emb"])}
    f = R / "pilot_onebit_D24_K1_s0.npz"
    if f.exists(): out["onebit"] = round(gain(np.load(f)["emb"][0] * O.LSB, "own"), 4)
    (O.H / "pilot.json").write_text(json.dumps(out, indent=1)); print(out)
