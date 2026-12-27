"""Real Gibbs sampling of the published model on its 271-spin graph, recorded for the video -> build/gibbs.json"""
import sys, json; from pathlib import Path; import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parent / "hf_release/word2energy")); from w2e import Word2Energy
m = Word2Energy(); N = m.graph["nodes"]; at = {n["name"]: i for i, n in enumerate(N)}; J = np.zeros((271, 271))
for e in m.graph["edges"]: J[at[e["u"]], at[e["v"]]] = J[at[e["v"]], at[e["u"]]] = e["J"]
col = np.array([n["colour"] for n in N]); hub = [at[f"y{b}"] for b in range(16)]; aux = m.cfg["auxiliary_fields"]
def run(a, b, sweeps, chains, seed=0, keep=False):
    f = np.array([m.h[m.id(a), int(n["name"][1:])] if n["name"][0] == "s" else m.g[m.id(b), int(n["name"][1:])] if n["name"][0] == "t" else aux[n["name"][0]] for n in N])
    r = np.random.default_rng(seed); x = np.where(r.random((chains, 271)) < .5, 1., -1.); H = lambda: -(x @ f) - .5 * ((x @ J) * x).sum(1); E, S, Y = [H()], [x[0].copy()], []
    for _ in range(sweeps):
        for k in (0, 1):
            i = col == k; x[:, i] = np.where(r.random((chains, i.sum())) < 1 / (1 + np.exp(-2 * (x @ J[:, i] + f[i]))), 1., -1.); E.append(H()); S.append(x[0].copy())
        Y.append((x[:, hub] > 0).mean(1).copy())
    return np.array(E), np.array(S), np.array(Y)
E, S, _ = run("music", "song", 40, 400, 3); print("energy start %.1f, after 1,2,5,10,40 sweeps" % E[0].mean(), [round(float(E[2 * k].mean()), 1) for k in (1, 2, 5, 10, 40)], "one chain", E[:14, 0].round(1))
out = dict(energy=E[:, 0].tolist(), mean=E.mean(1).tolist(), states=[[int(v) for v in s] for s in S], infer={})
for w in ("song", "album", "band", "river", "army"):
    _, S2, Y = run("music", w, 4000, 64, 5); q = Y[500:]; run_ = np.cumsum(q.mean(1)) / np.arange(1, len(q) + 1); out["infer"][w] = dict(sampled=float(q.mean()), exact=m.pair("music", w), running=run_[[0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 3499]].tolist(), hubs=[[int(v) for v in S2[1000 + 60 * k][hub]] for k in range(40)]); print(w, round(float(q.mean()), 3), round(m.pair("music", w), 3))
(R / "build/gibbs.json").write_text(json.dumps(out))
