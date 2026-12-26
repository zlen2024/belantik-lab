"""Independent judge: WordNet 3.0 synonyms against 100 frequency-matched distractors. Built from words and counts only; no embedding or teacher is read.
Queries used by any earlier panel or lexical validation list are removed. Pairs sharing the first four letters are removed (inflections, spelling variants).
Hash split: 25% of queries are DEV (free to use), 75% TEST (closed until the one frozen scoring)."""
import hashlib, json, sys; from pathlib import Path; import numpy as np
H = Path(__file__).resolve().parent; P = H.parents[2]; sys.path.insert(0, str(P)); from word_energy.w2e import wn
hh = lambda s: int(hashlib.sha256(("w2e-distill-2026|" + s).encode()).hexdigest()[:12], 16)
z = np.load(H.parent / "sgns_vocab5k_v1/runs/data/vocab.npz"); words = z["words"][:30000].tolist(); syns, _ = wn.lemma_synonyms(wn.parse_wordnet()); old = set(wn.DEMO)
big = json.loads((P / "hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8"))
for f in ("r0", "vocabcov"): old |= {p["anchor"] for p in json.loads((P / f"experiments/w2e/{f}/panel.json").read_text(encoding="utf8"))["panel"]}
n0 = len(old)
for f in ("wikilex_v1/wikilex_pairs.npz", "lexical_v1/lexical_pairs.npz"):
    u = np.load(P / "experiments/w2e" / f)
    for k in u.files:
        if "anchor" in k and "fit" not in k and "train" not in k: old |= {big[i] for i in np.unique(u[k]) if 0 <= i < len(big)}; print(f, k, u[k].shape)
print("excluded query words", n0, len(old)); out = {}
for V in (5000, 20000):
    ix = {w: i for i, w in enumerate(words[:V])}; Q = []
    for w, i in ix.items():
        g = [ix[x] for x in syns.get(w, []) if x in ix and x[:4] != w[:4]]
        if len(w) < 3 or not g or w in old: continue
        bad = {ix[x] for x in syns[w] if x in ix} | {i}; r = np.random.default_rng(hh(w) % 2 ** 32); D = []
        for a in g:                                     # distractors: rank within a factor 1.5 of the synonym
            lo, hi = int(a / 1.5), min(V, int(a * 1.5) + 60); c = [x for x in r.permutation(np.arange(lo, hi)) if x not in bad and words[x][:4] != w[:4]][:100]; D.append([int(x) for x in c])
        if min(map(len, D)) < 100: g, D = zip(*[(a, d) for a, d in zip(g, D) if len(d) == 100]) if any(len(d) == 100 for d in D) else ([], [])
        if g: Q.append(dict(q=i, gold=list(g), neg=list(D), part="dev" if hh(w) % 4 == 0 else "test"))
    out[V] = Q; print(V, {p: (sum(q["part"] == p for q in Q), sum(len(q["gold"]) for q in Q if q["part"] == p)) for p in ("dev", "test")}, [(words[q["q"]], [words[a] for a in q["gold"]][:4]) for q in Q if q["part"] == "dev"][100:106])
for V, Q in out.items():
    for p in ("dev", "test"): f = H / "runs" / f"judge_{p}_V{V}.json"; f.write_text(json.dumps([q for q in Q if q["part"] == p])); print(f.name, hashlib.sha256(f.read_bytes()).hexdigest()[:16])
