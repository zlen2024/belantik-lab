"""teacher + Wiktionary synonyms (retrofitting): dev only, benchmark pairs removed from the lexical edges"""
import json, sys, numpy as np, tch; from pathlib import Path; from tch import un, sc
P = tch.P; sys.path.insert(0, str(P/"experiments/w2e/bench9_v1")); import bench9
z = np.load(tch.O/"T.npz"); w = tch.w; ix = tch.ix; big = json.loads((P/"hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8"))
q = np.load(P/"experiments/w2e/wikilex_v1/wikilex_pairs.npz"); print({k: q[k].shape for k in q.files})
ban = {frozenset(r[:2]) for v in bench9.sets().values() for r in v} | {frozenset(l.split("\t")[:2]) for n in ("mturk287","simverb") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()}
e = {(ix[big[a]], ix[big[b]]) for a,b in q["fit_pos"] if big[a] in ix and big[b] in ix and frozenset((big[a],big[b])) not in ban}; e = np.array(sorted(e | {(b,a) for a,b in e})); print("directed edges in probe vocab", len(e), "words touched", len(set(e[:,0])), "in dev", len({i for v in tch.Dv.values() for i in np.r_[v[0],v[1]]} & set(e[:,0])))
G,V,W = [un(z[k].astype(np.float32)) for k in ("gnews","v3","wide")]; ok = z["gnews_ok"]>0; G[~ok] = un(W[~ok]@np.linalg.solve(W[ok].T@W[ok]+np.eye(900), W[ok].T@G[ok]))
X = un(np.concatenate([un(x-x.mean(0))*a for x,a in ((G,1),(V,1),(W,.7))],1)); X = un(X-X.mean(0)); f = lambda n,Y: print(f"{n:34s} mturk {sc(Y)[0]:.1f} simverb {sc(Y)[1]:.1f} mean {np.mean(sc(Y)):.1f}", flush=True); f("g+v+.7w", X)
u,s,_ = np.linalg.svd(X-X.mean(0), full_matrices=False); H = un(u[:,:300]*s[:300]**.75); f("PCA-300 p.75", H)
dg = np.bincount(e[:,0], minlength=len(w)).astype(np.float32); r = np.random.default_rng(0)
for nm, ed in (("synonyms", e), ("shuffled", np.c_[e[:,0], r.permutation(e[:,1])])):
    for beta in (.25,.5,1.):
        Y = X.copy()
        for _ in range(10): N = np.zeros_like(X); np.add.at(N, ed[:,0], Y[ed[:,1]]); Y = (X + beta*N/np.maximum(dg,1)[:,None])/(1+beta*(dg>0))[:,None]
        f(f"retrofit {nm} beta {beta}", un(Y-Y.mean(0)))
