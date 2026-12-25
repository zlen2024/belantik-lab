"""Fresh DEV/TEST from WikiText-103 articles whose title is in no WikiText-2 split. FIT is the same 190 WT2 articles as v1.

Excluding every WikiText-2 title also excludes holdout, PW-EVAL and GATE text. SemCor is not opened."""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
V1 = HERE.parent / "sgns_spin_v1"
HEAD = re.compile(r"^\s*=\s*([^=\n]+?)\s*=\s*$")
N_DEV, N_TEST, MAX_EVAL, N_NEG = 50, 200, 200_000, 20
OUT = HERE / "runs" / "data.npz"


def wt2_titles():
    out = set()
    for split in ("train", "validation"):
        rows = pq.read_table(ROOT / f"data/wikitext2/{split}.parquet", columns=["text"]).column("text").to_pylist()
        out |= {m.group(1).strip().casefold() for r in rows if (m := HEAD.match(r))}
    return out


def wt103_articles(skip):
    """Stream the first parquet; yield (title, rows) for articles not in `skip`."""
    f = pq.ParquetFile(ROOT / "data/wikitext103/train-00000-of-00002.parquet")
    title, rows, prev, pending = None, [], "x", None
    for batch in f.iter_batches(batch_size=4000, columns=["text"]):
        for row in batch.column("text").to_pylist():
            if pending is not None:                       # a heading needs a blank line on both sides
                if not row.strip():
                    if title and title not in skip:
                        yield title, rows
                    title, rows = pending, []
                pending = None
            m = HEAD.match(row)
            if m and not prev.strip():
                pending = m.group(1).strip().casefold()
            elif row.strip() and not row.lstrip().startswith("="):
                rows.append(row)
            prev = row


def main():
    from scripts.build_wikitext2_document_data import TOK
    z = np.load(V1 / "runs" / "data.npz"); words = [str(w) for w in z["words"]]; idx = {w: i for i, w in enumerate(words)}
    skip = wt2_titles(); sha = lambda s: hashlib.sha256(("spin-scale-v2:" + s).encode()).hexdigest()
    pool = {}
    for t, rows in wt103_articles(skip):
        if len(rows) >= 5:
            pool[t] = rows
        if len(pool) >= 2000:
            break
    pick = sorted(pool, key=sha)[:N_DEV + N_TEST]; assert len(pick) == N_DEV + N_TEST
    c = z["count"]; f = c / c.sum(); keep = np.minimum(1, np.sqrt(1e-3 / f) + 1e-3 / f); rng = np.random.default_rng(20261225)
    out = dict(fit_pairs=z["fit_pairs"], noise=z["noise"], count=c, words=z["words"]); info = dict(fit_pairs=len(z["fit_pairs"]), wt2_titles_excluded=len(skip))
    for name, titles in (("dev", pick[:N_DEV]), ("test", pick[N_DEV:])):
        pairs, doc = [], []
        for di, t in enumerate(titles):
            for r in pool[t]:
                x = np.array([idx[w] for w in TOK.findall(r.lower()) if w in idx], int); x = x[rng.random(len(x)) < keep[x]]
                for o in range(1, 6):
                    a, b = x[:-o], x[o:]; m = a != b
                    pairs += [np.stack([a[m], b[m]], 1), np.stack([b[m], a[m]], 1)]; doc.append(np.full(2 * m.sum(), di))
        p, d = np.concatenate(pairs).astype(np.int32), np.concatenate(doc).astype(np.int32)
        info[name] = dict(articles=len(titles), directed_pairs=len(p), title_sha=hashlib.sha256("\n".join(sorted(titles)).encode()).hexdigest())
        if len(p) > MAX_EVAL:
            k = np.sort(rng.choice(len(p), MAX_EVAL, replace=False)); p, d = p[k], d[k]
        out[f"{name}_pairs"], out[f"{name}_doc"] = p, d
        out[f"{name}_neg"] = p[rng.integers(0, len(p), (len(p), N_NEG)), 1]
        out[f"{name}_neg_noise"] = rng.choice(len(words), (len(p), 5), p=z["noise"]).astype(np.int32)
    OUT.parent.mkdir(exist_ok=True); assert not OUT.exists(), "data already built"
    np.savez_compressed(OUT, **out); info["sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (HERE / "data_manifest.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info))


if __name__ == "__main__":
    main()
