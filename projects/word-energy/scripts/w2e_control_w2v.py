"""Pretrained word2vec control on the frozen WordNet panel (prereg W2E_CORPUS_SCALE_PREREG sec 3, 4, 6). No training."""
import hashlib, json, pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e import r0

V_SEL = 150000
MIN_COUNT = 5
BIN = ROOT / "data/word2vec_gnews/GoogleNews-vectors-negative300.bin"
OUT = ROOT / "experiments/w2e/corpus103"


def read_bin(path, want):
    vecs = {}
    with open(path, "rb", buffering=1 << 24) as f:
        n, d = map(int, f.readline().split())
        for _ in range(n):
            w = bytearray()
            while True:
                c = f.read(1)
                if c == b" ":
                    break
                if c != b"\n":
                    w += c
            raw = f.read(4 * d)
            ws = w.decode("utf-8", "ignore")
            if ws in want:
                vecs[ws] = np.frombuffer(raw, dtype="<f4").copy()
    return vecs, n, d


def main():
    counts = pickle.load(open(OUT / "counts.pkl", "rb"))
    vocab = sorted((w for w, c in counts.items() if c >= MIN_COUNT), key=lambda w: (-counts[w], w))[:V_SEL]
    idx = {w: i for i, w in enumerate(vocab)}
    P = json.load(open(ROOT / "experiments/w2e/vocabcov/panel.json"))["panel"]
    panel = []
    for p in P:
        gv = [w for w in p["gold"] if w in idx]
        panel.append({"anchor": p["anchor"], "tertile": p["tertile"], "gold_orig": p["gold"], "gold_in_vocab": gv})
    elig = [p for p in panel if p["anchor"] in idx and p["gold_in_vocab"]]
    vecs, n, d = read_bin(BIN, set(vocab))
    print("gnews entries", n, "vocab found", len(vecs), "of", len(vocab))
    M = np.zeros((len(vocab), d), np.float32)
    have = np.zeros(len(vocab), bool)
    for w, v in vecs.items():
        i = idx[w]
        M[i] = v / max(np.linalg.norm(v), 1e-12)
        have[i] = True
    a_idx = np.array([idx[p["anchor"]] for p in elig])
    gold = [set(idx[w] for w in p["gold_in_vocab"]) for p in elig]
    # pretrained cosine; OOV candidates -inf; OOV anchors score all -inf for candidates (miss by rule)
    S = M[a_idx] @ M.T
    S = S.astype(np.float64)
    S[:, ~have] = -np.inf
    S[~have[a_idx], :] = -np.inf
    order_w = r0.rank_rows(S, a_idx)
    cnt = np.array([counts[w] for w in vocab], dtype=np.float64)
    Sf = np.tile(cnt, (len(a_idx), 1))
    order_f = r0.rank_rows(Sf, a_idx)
    # OOV anchors: miss = zero (frozen)
    mrr_w, hit_w, rec_w = r0.metrics_from_order(order_w, gold)
    oov_a = ~have[a_idx]
    mrr_w[oov_a] = hit_w[oov_a] = rec_w[oov_a] = 0.0
    mrr_f, hit_f, rec_f = r0.metrics_from_order(order_f, gold)
    cl = r0.clusters(elig)
    res = {
        "V": len(vocab), "n_eligible": len(elig), "gold_cov_orig": sum(len(p["gold_in_vocab"]) for p in panel) / sum(len(p["gold_orig"]) for p in panel),
        "gnews_bin_sha256": "6cb30ecf940501bdb0a0b2921562d4008ab3e461c342b44b48f801211f9c0f8e", "gnews_entries": n,
        "oov_candidates_frac": float(1 - have.mean()), "oov_anchors": int(oov_a.sum()),
        "oov_gold_in_vocab_frac": float(np.mean([not have[g] for p in elig for g in [idx[w] for w in p["gold_in_vocab"]]])),
        "pretrained": {"MRR10": float(mrr_w.mean()), "Hit10": float(hit_w.mean()), "Recall10": float(rec_w.mean())},
        "freq_baseline": {"MRR10": float(mrr_f.mean()), "Hit10": float(hit_f.mean()), "Recall10": float(rec_f.mean())},
        "gain_mrr10": r0.cluster_bootstrap(mrr_w - mrr_f, cl),
        "gain_hit10": r0.cluster_bootstrap(hit_w - hit_f, cl),
        "per_anchor": [{"anchor": p["anchor"], "tertile": p["tertile"], "mrr": float(m), "hit": float(h), "top10": [vocab[j] for j in order_w[i][:10]], "oov": bool(oov_a[i])} for i, (p, m, h) in enumerate(zip(elig, mrr_w, hit_w))],
    }
    ok = res["gain_mrr10"]["L95"] > 0 and res["pretrained"]["MRR10"] >= 0.10
    res["control_sensitive"] = bool(ok)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "control_w2v.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_anchor"}, indent=1))


if __name__ == "__main__":
    main()
