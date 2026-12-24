"""Step 0: identities, auxiliary spins, and THRML against enumeration. Writes step0_result.json. No corpus is read."""
import json, sys, time
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
import spin_sgns as M
HERE = Path(__file__).resolve().parent; R = {}; ok = {}


def moments(st, p, D):
    y, s, t = st[:, 0], st[:, 1:1 + D], st[:, 1 + D:1 + 2 * D]
    return np.concatenate([p @ s, p @ t, p @ (s * t), [p @ y]])


def identities():
    r = np.random.default_rng(1); e1 = e2 = e3 = 0.
    for i in range(200):
        J = [.1, .5, 1.][i % 3]; h, g = r.normal(0, 1, (2, 4)); st, p = M.enumerate_threebody(h, g, J)
        sc = float(M.score(h, g, J)); e1 = max(e1, abs(p[st[:, 0] > 0].sum() - 1 / (1 + np.exp(-sc))))
        if i < 40:
            for lab in (True, False):
                c = st[:, 0] == (1 if lab else -1); pc = np.where(c, p, 0); pc /= pc.sum(); d = moments(st, p, 4)[:8] - moments(st, pc, 4)[:8]
                loss = lambda hh, gg: -np.log((lambda s_, q: q[(s_[:, 0] > 0) == lab].sum())(*M.enumerate_threebody(hh, gg, J)))
                fd = np.array([(loss(h + v[:4], g + v[4:]) - loss(h - v[:4], g - v[4:])) / 2e-5 for v in np.eye(8) * 1e-5]); e2 = max(e2, abs(fd - d).max())
                ag = np.concatenate(M.exact_pair_grad(J)(None, jnp.asarray(h), jnp.asarray(g), jnp.asarray(lab))); e3 = max(e3, abs(ag - d).max())
    h, g = r.normal(0, .1, (2, 2000, 64)); small = np.corrcoef(M.score(h, g, .5), (h * g).sum(1))[0, 1]
    ga = 0.
    for J in (.1, .3, .5, 1.):
        for D in (1, 2, 3):
            al = .85 if J < 1 else 1.3
            G = M.PairGraph(D, J, True, al, .75); h, g = r.normal(0, 1, (2, D)); st, p = M.enumerate_pairwise(G, h, g); k = 1 + 2 * D
            code = ((st[:, :k] > 0) @ (1 << np.arange(k))); mp = np.bincount(code, p, 2 ** k)
            s3, p3 = M.enumerate_threebody(h, g, J); m3 = np.bincount(((s3 > 0) @ (1 << np.arange(k))), p3, 2 ** k); ga = max(ga, abs(mp / m3 - 1).max())
    R["identities"] = dict(posterior_vs_sigmoid=e1, gradient_vs_finite_difference=e2, autodiff_vs_moments=e3, small_field_corr=small, aux_graph_max_rel_error=ga)
    ok["identities"] = bool(e1 < 1e-12 and e2 < 1e-7 and e3 < 1e-10 and small > .999 and ga < 1e-10)


def structure():
    G = M.PairGraph(8, .5); aux = {i for i, x in enumerate(G.roles) if x == "aux"}
    R["graph"] = dict(nodes=G.n, edges=len(G.edges), degree_min=int(G.degrees().min()), degree_mean=float(G.degrees().mean()), degree_max=int(G.degrees().max()), y_degree=int(G.degrees()[0]), couplings=G.q)
    ok["graph"] = bool(G.degrees().max() <= 16 and all((u in aux) != (v in aux) for u, v in G.edges) and len(set(G.edges)) == len(G.edges))


def sampler(chains=4096, W=100, S=60):
    D = 8; r = np.random.default_rng(2); rows = []; r0 = r.normal(0, 1, (2, D))
    def run(G, h, g, clamp, lab, key):
        f = jax.jit(jax.vmap(lambda k: 2. * G.draw(k, h, g, jnp.asarray(lab), W, S, clamp, want_y=not clamp).astype(h.dtype) - 1))
        x = np.asarray(f(jax.random.split(key, chains))); y = x[..., 2 * D] if not clamp else np.full(x.shape[:2], 1. if lab else -1.); s, t = x[..., :D], x[..., D:2 * D]
        q = np.concatenate([s, t, s * t, y[..., None]], -1); m = q.mean(1); half = np.stack([q[:, :S // 2].mean(1), q[:, S // 2:].mean(1)], 1)
        w = q.var(1).mean(0); rh = np.sqrt(1 + m.var(0, ddof=1) / np.maximum(w, 1e-9) - 1 / S); drift = abs(half[:, 0].mean(0) - half[:, 1].mean(0)).max()
        return m.mean(0), m.std(0, ddof=1) / chains ** .5, drift, rh.max()
    n = 0
    for scale in (.3, 1.):
        h, g = jnp.asarray(r0 * scale)
        for J in (.5, 0.):
            st, p = M.enumerate_threebody(np.asarray(h), np.asarray(g), J)
            for pw in (True, False):
                G = M.PairGraph(D, J, pw)
                for clamp, lab in ((False, True), (True, True), (True, False)):
                    pc = p if not clamp else np.where(st[:, 0] == (1 if lab else -1), p, 0) ; pc = pc / pc.sum(); ref = moments(st, pc, D)
                    m, se, drift, _ = run(G, h, g, clamp, lab, jax.random.key(100 + n)); n += 1
                    z = np.where(se > 0, (m - ref) / np.maximum(se, 1e-12), 0)
                    rows.append(dict(scale=scale, J=J, graph="pairwise+aux" if pw else "three-body", phase="free" if not clamp else f"y={'+1' if lab else '-1'}", max_abs_err=float(abs(m - ref).max()), max_z=float(abs(z).max()), half_drift=float(drift)))
    R["thrml_vs_enumeration"] = rows; ok["thrml"] = all(x["max_z"] < 4.5 and x["max_abs_err"] < .02 for x in rows)
    G = M.PairGraph(D, .5); G.q = dict(G.q, yb=0.)      # deliberately wrong gadget: the test must notice
    h, g = jnp.asarray(r0 * .3); st, p = M.enumerate_threebody(np.asarray(h), np.asarray(g), .5)
    m, se, _, _ = run(G, h, g, False, True, jax.random.key(999)); R["negative_control_max_z"] = float(abs((m - moments(st, p, D)) / se).max()); ok["negative_control_detected"] = R["negative_control_max_z"] > 20


def estimator(n=24, B=1536):
    r = np.random.default_rng(3); l = np.arange(B) % 6 == 0; h = r.normal(0, .7, (B, 8)); g = np.where(l[:, None], 1, -.5) * h * .6 + r.normal(0, .5, (B, 8))
    h, g, l = jnp.asarray(h, jnp.float32), jnp.asarray(g, jnp.float32), jnp.asarray(l); ex = np.concatenate(M.exact_pair_grad(.5)(None, h, g, l), 1); G = M.PairGraph(8, .5); R["estimator"] = {}
    for est in ("split", "two_phase"):
        f = jax.jit(M.sampled_pair_grad(G, 16, 32, 16, 32, est)); acc = v = 0.; f(jax.random.key(0), h, g, l); t = time.time()
        for i in range(n):
            q = np.concatenate(f(jax.random.key(50 + i), h, g, l), 1); acc = acc + q; v += ((q - ex) ** 2).mean() / n
        R["estimator"][est] = dict(slope=float((acc / n * ex).sum() / (ex ** 2).sum()), slope_se=float((v / n / ex.size / (ex ** 2).mean()) ** .5), noise_rms=float(v ** .5), exact_rms=float((ex ** 2).mean() ** .5), pairs_per_s=B * n / (time.time() - t))
    ok["estimator_unbiased"] = abs(R["estimator"]["split"]["slope"] - 1) < .03


if __name__ == "__main__":
    t = time.time(); [f() for f in (identities, structure, sampler, estimator)]
    R["checks"] = ok; R["passed"] = all(ok.values()); R["seconds"] = time.time() - t
    (HERE / "step0_result.json").write_text(json.dumps(R, indent=2, default=float)); print(json.dumps(R, indent=1, default=float))
