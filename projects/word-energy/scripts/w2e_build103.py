"""Tokenise WT103 (WT2-train articles excluded) to vocab ids at V=150k; dev = 1% of articles by title hash."""
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.w2e import corpus103 as C, data as D
OUT = ROOT / "experiments/w2e/corpus103"; V = 150000
counts = pickle.load(open(OUT / "counts.pkl", "rb"))
vocab = sorted((w for w, c in counts.items() if c >= 5), key=lambda w: (-counts[w], w))[:V]
idx = {w: i for i, w in enumerate(vocab)}
ex = C.wt2_train_titles()
ids, doc, dev_flag, titles = [], [], [], []
d = 0
for title, rows in C.articles():
    if title in ex: continue
    is_dev = int(hashlib.sha256(("w2e-103-dev|" + title).encode()).hexdigest(), 16) % 100 == 0
    a = []
    for r in rows:
        w = D.TOK.findall(r.lower())
        if not w: continue
        a.extend(idx.get(x, -1) for x in w); a.extend([-1, -1])
    ids.append(np.asarray(a, np.int32)); doc.append(np.full(len(a), d, np.int32)); dev_flag.append(is_dev); titles.append(title); d += 1
dev_flag = np.array(dev_flag)
ids_all = np.concatenate(ids); doc_all = np.concatenate(doc)
# separators carry doc id too, mark them via ids=-1; valid_pairs requires all span in vocab so fine
isdev_tok = dev_flag[doc_all]
np.savez(OUT / "tokens.npz", ids=ids_all, doc=doc_all, dev_token=isdev_tok)
(OUT / "vocab150k.json").write_text(json.dumps(vocab))
man = {"V": V, "n_articles": d, "n_dev_articles": int(dev_flag.sum()), "n_tokens_incl_sep": int(len(ids_all)), "in_vocab_frac": float((ids_all >= 0).sum() / (ids_all.size - 2 * 0)),
       "vocab_sha256": hashlib.sha256("\n".join(vocab).encode()).hexdigest(), "dev_rule": "sha256('w2e-103-dev|'+title) % 100 == 0",
       "kept_titles_sha256": hashlib.sha256("\n".join(sorted(titles)).encode()).hexdigest(), "note": "vocab chosen from counts incl. dev articles (small leak of frequency only)"}
(OUT / "tokens_manifest.json").write_text(json.dumps(man, indent=1)); print(man)
