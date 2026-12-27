"""Results figure of the chapter; every value is read from the frozen result files."""
import json; from pathlib import Path; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(__file__).resolve().parents[1]; W = P / "experiments/w2e"; rd = lambda f: json.loads((W / f).read_text(encoding="utf8"))
g = rd("sgns_vocab5k_v1/test_result.json")["gains"]; m = {k: v["mean3"] for k, v in rd("sim9_final/result.json")["mean"].items()}
A = [("Word2Vec", g["w2v"], 0), ("Chain, exact gradient", g["exact_K125"], 0), ("Chain, THRML samples", g["spin_K125"], 1), ("No chain, exact gradient", g["exact_K0"], 0), ("No chain, THRML samples", g["spin_K0"], 0), ("J = 0 (null check)", g["J0"], 0)]
B = [("Teacher (300-d)", m["teacher"], 0), ("Word2Vec, same teacher", m["Word2Vec same pairs"], 0), ("Wheels, exact expectations", m["same, exact formula"], 0), ("Wheels, THRML samples", m["spin THRML"], 1), ("PCA-96 of teacher", m["PCA-96 p1 of teacher"], 0), ("Google News, centred", m["Google News, centred"], 0)]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11}); f, ax = plt.subplots(1, 2, figsize=(10, 3.1))
for a, R, t, fm in ((ax[0], A, "(a) From random numbers, 5,000 words: gain (AUC − 0.5)", "{:.4f}"), (ax[1], B, "(b) Taught by vectors, 30,168 words: 100 × Spearman", "{:.1f}")):
    y = range(len(R))[::-1]; a.barh(y, [r[1] for r in R], color=["#0F7F5A" if r[2] else "#B4BDCB" for r in R], height=.62); a.set_yticks(y, [r[0] for r in R]); a.set_title(t, fontsize=11, loc="left", x=-.42); a.set_xlim(0, max(r[1] for r in R) * 1.18); a.spines[["top", "right"]].set_visible(False)
    for i, r in zip(y, R): a.text(max(r[1], 0) + a.get_xlim()[1] * .012, i, fm.format(r[1]), va="center")
f.tight_layout(); f.savefig(P / "thesis/figures/results.png", dpi=200)


def graph(src, out):
    """Whole graph and one wheel, drawn from the saved edge list and grid positions (ideal Z1 grid)."""
    g = rd(src); N = g["nodes"]; ix = {n["name"]: n for n in N}; ed = [(N[e[0]], N[e[1]], e[2]) if isinstance(e, list) else (ix[e["u"]], ix[e["v"]], e["J"]) for e in g["edges"]]
    used = {n["name"] for e in ed for n in e[:2]}; N = [n for n in N if n["name"] in used]; C = dict(s="#1769C2", t="#D9600B", a="#98A2B3", b="#98A2B3", c="#98A2B3", y="#7440C9", r="#0F7F5A")
    L = dict(s="s: word", t="t: context or second word", a="a, b', c: auxiliary", y="y: hub", r="r: relay"); f, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[3.2, 1]))
    chain = lambda u, v: "r" in (u["name"][0], v["name"][0]); w0 = {n["name"] for n in N if n["name"] in ("y0", *[k + str(d) for k in "stabc" for d in range(3)])}
    for a, z in ((ax[0], 0), (ax[1], 1)):
        for u, v, J in ed:
            if z and not {u["name"], v["name"]} <= w0: continue
            a.plot(*zip(u["xy"], v["xy"]), color="#0F7F5A" if chain(u, v) else "#C62F45" if J < 0 else "#5B6575", lw=2.2 if chain(u, v) else 1.1 if z else .5, zorder=1)
        for k in "stabcyr":
            q = [n["xy"] for n in N if n["name"][0] == k and (not z or n["name"] in w0)]
            if q: a.scatter(*zip(*q), s=170 if z else 9 if k != "y" else 16, color=C[k], zorder=2, label=None if z else L.get(k))
        if z:
            for n in N:
                if n["name"] in w0: a.text(*n["xy"], n["name"].replace("b", "b'"), color="white", ha="center", va="center", fontsize=7.5, zorder=3)
        a.set_xlabel("Z1 grid x"); a.set_ylabel("Z1 grid y"); a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9, loc="upper left"); ax[0].set_title(f"Whole graph: {len(N)} connected spins, {len(ed)} couplings", fontsize=11, loc="left"); ax[1].set_title("One wheel", fontsize=11, loc="left"); f.tight_layout(); f.savefig(P / "thesis/figures" / out, dpi=200); print(out, len(N), len(ed), len(w0))


graph("sgns_vocab5k_v1/graph.json", "graph_chain.png"); graph("sim9_v3/graph.json", "graph_wheels.png")
