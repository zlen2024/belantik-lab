"""Shared inputs for V = 30,000 frequent words + every word (not score) of the nine sets and two dev sets that v4 knows. Writes runs/src.npz (gnews, v3, wide, v4 rows) and runs/teacher_default.npz (plan default: gnews + v3 + .7 wide, centred, PCA-300, power .5)."""
import sys, json; from pathlib import Path; import numpy as np; from safetensors import safe_open
H = Path(__file__).resolve().parent; P = H.parents[2]; sys.path.insert(0, str(H.parent / "bench9_v1")); import bench9
un = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def cov_svd(X, k): e, v = np.linalg.eigh(X.T @ X); v = v[:, ::-1][:, :k]; return X @ v, np.sqrt(np.maximum(e[::-1][:k], 1e-9))          # scores U*s, s
def mix(z, w=(1, 1, .7)): return un(np.concatenate([(lambda x: un(x - x.mean(0)) * a)(un(z[k].astype(np.float32))) for k, a in zip(("gnews", "v3", "wide"), w) if a], 1))
def flat(X, k=300, p=.5): X = X - X.mean(0); Y, s = cov_svd(X, k); return un(Y * (s / s[0]) ** (p - 1))
if __name__ == "__main__":
    w4 = json.loads((P / "hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8")); big = {x: i for i, x in enumerate(w4)}; w = [x for x in np.load(H.parent / "sgns_vocab5k_v1/runs/data/vocab.npz")["words"][:30000].tolist() if x in big]; base = len(w); s = set(w)
    B = {x for r in bench9.sets().values() for q in r for x in q[:2]} | {x for n in ("mturk287", "simverb") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines() for x in l.split("\t")[:2]}; w += sorted(x for x in B if x in big and x not in s); ix = np.array([big[x] for x in w])
    def st(f, cut):
        with safe_open(f, "np") as t:
            k = [q for q in t.keys() if "field" in q][0]; sl = t.get_slice(k); n = sl.get_shape(); o = np.zeros((len(ix), min(cut, n[1])), np.float16)
            for a in range(0, n[0], 20000): m = (ix >= a) & (ix < a + 20000); o[m] = sl[a:min(a + 20000, n[0])][ix[m] - a][:, :cut]
        return o
    R = P / "hf_release"; o = dict(v3=st(R / "word2energy-v3/model.safetensors", 768), wide=st(R / "word2energy-v2/model-wide.safetensors", 900), v4=st(R / "word2energy-v4/model.safetensors", 900)); z = np.load(P / "experiments/w2e/v5_gnews/gnews_rows.npz"); g = z["vectors"][ix].astype(np.float32); ok = z["found"][ix] > 0
    W = un(o["wide"].astype(np.float32)); G = un(g); G[~ok] = un(W[~ok] @ np.linalg.solve(W[ok].T @ W[ok] + np.eye(W.shape[1]), W[ok].T @ G[ok])); o["gnews"] = G.astype(np.float16); np.savez(H / "runs/src.npz", words=np.array(w), base=base, gnews_found=ok, **o)
    X = flat(mix(o)); np.savez(H / "runs/teacher_default.npz", words=np.array(w), X=X.astype(np.float16)); ban = sorted({tuple(sorted((w.index(a), w.index(b)))) for r in list(bench9.sets().values()) for a, b, _ in r if a in big and b in big} | {tuple(sorted((w.index(l.split("\t")[0]), w.index(l.split("\t")[1])))) for n in ("mturk287", "simverb") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines() if l.split("\t")[0] in big and l.split("\t")[1] in big}); np.save(H / "runs/banned_pairs.npy", np.array(ban, np.int32)); print(len(w), "words, frequent", base, "google news missing", int((~ok).sum()), "banned pairs", len(ban))
