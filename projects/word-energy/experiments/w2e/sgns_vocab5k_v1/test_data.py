"""Tokenises the 300 reserved TEST articles with the frozen TRAIN vocabulary. Run once, after PROTOCOL.md is committed and all arms are trained."""
import hashlib, json, sys
import numpy as np
from titles import FILES, articles, HERE, ROOT, h
sys.path.insert(0, str(ROOT)); from scripts.build_wikitext2_document_data import TOK
def build():
    D = HERE / "runs/data"; f = D / "tok_test.bin"; assert not f.exists(); T = json.loads((D / "split.json").read_text())["test"]; assert h(T) == json.loads((HERE / "manifest_split.json").read_text())["test"]["title_sha"]
    rank = {w: i for i, w in enumerate(np.load(D / "vocab.npz")["words"].tolist())}; want = set(T); got = {t: [] for t in T}
    for p in FILES:
        for t, rows in articles(p):
            if t in want and len(rows) >= 5: got[t].extend(x for row in rows for x in [rank.get(w, 65535) for w in TOK.findall(row.lower())] + [65534])
    assert all(got.values()); a = [np.array(got[t], np.uint16) for t in T]; np.concatenate(a).tofile(f); np.save(D / "art_test.npy", np.r_[0, np.cumsum([len(x) for x in a])]); return hashlib.sha256(f.read_bytes()).hexdigest()
