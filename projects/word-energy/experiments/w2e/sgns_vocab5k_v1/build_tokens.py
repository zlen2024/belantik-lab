"""Pass 2: tokenise the first N_TRAIN TRAIN articles (hash order) and DEV. TEST articles are skipped before tokenising. Output on disk, read by memmap:
tok_train.bin / tok_dev.bin uint16 global rank (65535 = outside the top 65,534; 65534 = end of row), art_*.npy = start of every article in hash order, vocab.npz = words and TRAIN counts."""
import array, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from titles import FILES, articles, HERE
from scripts.build_wikitext2_document_data import TOK
N_TRAIN, OOV, EOR = 12_000, 65535, 65534
t0 = time.time(); S = json.loads((HERE / "split.json").read_text()); rank = {t: ("train", i) for i, t in enumerate(S["train"][:N_TRAIN])} | {t: ("dev", i) for i, t in enumerate(S["dev"])}
test = set(S["test"]); vocab = {}; tmp = HERE / "tmp.u32"; spans = {"train": [], "dev": []}; pos = 0; n_tok = {"train": 0, "dev": 0}
END = 2 ** 32 - 1
with open(tmp, "wb") as o:
    for f in FILES:
        for t, rows in articles(f):
            if t not in rank or len(rows) < 5: continue
            assert t not in test
            a = array.array("I"); part, r = rank[t]
            for row in rows:
                for w in TOK.findall(row.lower()): a.append(vocab.setdefault(w, len(vocab)))
                a.append(END)
            a.tofile(o); spans[part].append((r, pos, pos + len(a))); pos += len(a); n_tok[part] += len(a) - len(rows)
        print(f.name, n_tok, len(vocab), f"{time.time() - t0:.0f}s", flush=True)
m = np.memmap(tmp, np.uint32, "r"); cnt = np.zeros(len(vocab), np.int64)
# counts by blocks (cheap): only TRAIN spans
buf = []; size = 0
def flush():
    global buf, size, cnt
    if buf: x = np.concatenate(buf); cnt += np.bincount(x[x != END], minlength=len(cnt)); buf, size = [], 0
for _, a, b in spans["train"]:
    buf.append(np.asarray(m[a:b])); size += b - a
    if size > 5_000_000: flush()
flush(); assert cnt.sum() == n_tok["train"]
words = np.array(list(vocab)); order = np.lexsort((words, -cnt)); top = order[:65534]; mp = np.full(len(vocab), OOV, np.uint16); mp[top] = np.arange(len(top)); 
info = {}
for part in ("train", "dev"):
    st = [0]
    with open(HERE / f"tok_{part}.bin", "wb") as o:
        for r, a, b in sorted(spans[part]):
            x = np.asarray(m[a:b]); e = x == END; y = np.full(len(x), EOR, np.uint16); y[~e] = mp[x[~e]]; y.tofile(o); st.append(st[-1] + len(y))
    np.save(HERE / f"art_{part}.npy", np.array(st)); info[part] = dict(articles=len({r for r, _, _ in spans[part]}), tokens=n_tok[part], sha256=hashlib.sha256((HERE / f"tok_{part}.bin").read_bytes()).hexdigest())
np.savez_compressed(HERE / "vocab.npz", words=words[top], count=cnt[top]); del m, x, y, e; tmp.unlink()
c = cnt[order]; info["types"] = len(vocab); info["by_V"] = {V: dict(token_coverage=round(float(c[:V].sum() / c.sum()), 4), count_of_last_word=int(c[V - 1])) for V in (1000, 5000, 10000, 20000, 30000)}
(HERE / "manifest_tokens.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info), f"{time.time() - t0:.0f}s")
