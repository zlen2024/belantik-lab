"""Local gate before paying: THRML lookup update against the exact lookup update. Trained and random tables; needs slope in [.95, 1.05]. No benchmark, no scores."""
import sys, json, time; t0 = time.time(); import sim, lut, pool_lut as pl, numpy as np, jax, jax.numpy as jnp; from sim import R, eng, rw
z = np.load("runs/payload_final.npz"); T = sim.Teacher(z["X"], z["banned"], dict(sim.DEF, s=1.2)); w, x, y, m = T.draw(1, 100); w, x, y = [a.ravel()[m.ravel()] for a in (w, x, y)]; N, REP, S = 256, 8, 128; r = np.random.default_rng(0).choice(len(w), N, replace=False); w, x, y = w[r], x[r], y[r]
i = json.load(open("runs/soft_K1.25_J1.0_D96_p28M_s1.json")); tabs = dict(trained=np.asarray(sim.fields(np.load("runs/soft_K1.25_J1.0_D96_p28M_s1.npy"), i)), start=np.random.default_rng([1, 1]).normal(0, .1, (T.V, 96)).astype(np.float32)); out = {}
print("LUT", pl.LUT[[0, 256, 512, 600, 768, 1024]], "monotone", bool((np.diff(pl.LUT) >= 0).all()))
with eng.patched(True, True):
    f = jax.jit(lambda k, h, g, y: pl.parts(k, h, g, y, 0., S))
    for n, E in tabs.items():
        h, g = jnp.asarray(E[w]), jnp.asarray(E[x]); Y = jnp.asarray(y); ex = np.asarray(lut.lut_exact(None, h, g, Y, 0., 0)); q = [f(jax.random.key(50 + k), h, g, Y) for k in range(REP)]
        assert all(a.dtype == jnp.int32 for a in q[0]); D = np.mean([np.asarray(d) for _, d, _ in q], 0); Rr = np.array([np.asarray(e)[:, 0] for e, _, _ in q]); inc = np.mean([-np.asarray(e) * np.asarray(d) for e, d, _ in q], 0)
        p = np.asarray(jax.nn.sigmoid(rw.log_R(h, g, 3) + lut.f0).mean(1)); P = np.interp(np.log(p) - np.log1p(-p) - lut.f0, lut.x, lut.gx); err = 256 * (P - y / 8); s_err = float(np.polyfit(err, Rr.mean(0), 1)[0]); a = np.asarray(ex); sl = float((inc * a).sum() / (a * a).sum() / (256 * S)); boot = [float((inc[b] * a[b]).sum() / (a[b] ** 2).sum() / (256 * S)) for b in np.random.default_rng(1).integers(0, N, (1000, N))]
        out[n] = dict(update_slope=round(sl, 4), ci=np.percentile(boot, (2.5, 97.5)).round(4).tolist(), error_slope=round(s_err, 4), error_bias_of_256=round(float((Rr.mean(0) - err).mean()), 3), noise_sd_P=round(float(np.sqrt((Rr / 256).var(0, ddof=1).mean())), 4), update_corr=round(float(np.corrcoef(inc.ravel(), a.ravel())[0, 1]), 4)); print(n, out[n], f"{time.time() - t0:.0f}s", flush=True)
out["passed"] = all(.95 <= v["update_slope"] <= 1.05 for v in out.values()); json.dump(out, open("../sim9_v3/slope.json", "w"), indent=1); print("PASS" if out["passed"] else "FAIL")
