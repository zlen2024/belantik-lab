"""Pass 1: titles only, no tokenising. Freezes DEV/TEST by title hash, writes manifest_split.json. TEST text is never tokenised by any script here.
Pool = WikiText-103 train articles (both parquets) with >= 5 text rows, minus every WikiText-2 title, minus ALL 2,000 titles of the old hashed pool (ranks 0-1999)."""
import hashlib, importlib.util, json, sys, time
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; E = ROOT / "experiments/w2e"
s = importlib.util.spec_from_file_location("d1", E / "sgns_scale_v1/data.py"); d1 = importlib.util.module_from_spec(s); s.loader.exec_module(d1)
N_DEV, N_TEST = 100, 300
FILES = [ROOT / f"data/wikitext103/train-0000{i}-of-00002.parquet" for i in (0, 1)]
sha = lambda t, salt: hashlib.sha256((salt + t).encode()).hexdigest()
h = lambda a: hashlib.sha256("\n".join(sorted(a)).encode()).hexdigest()


def articles(path, skip=frozenset()):
    """Same heading rule as sgns_scale_v1/data.py (so the old pool is reproduced), but takes the file and keeps the last article.
    Every article, wanted or not, moves the state; rows of skipped titles are dropped unread."""
    title, rows, prev, pending = None, [], "x", None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4000, columns=["text"]):
        for row in batch.column("text").to_pylist():
            if pending is not None:
                if not row.strip():
                    if title and title not in skip: yield title, rows
                    title, rows = pending, []
                pending = None
            m = d1.HEAD.match(row)
            if m and not prev.strip(): pending = m.group(1).strip().casefold()
            elif row.strip() and not row.lstrip().startswith("="): rows.append(row)
            prev = row
    if title and title not in skip: yield title, rows


def main():
    t0 = time.time(); wt2 = d1.wt2_titles(); old, seen, dup = [], {}, set(); first = {}
    for fi, f in enumerate(FILES):
        for t, rows in articles(f, wt2):
            if len(rows) < 5: continue
            if len(first) < 2000 and fi == 0: first[t] = 1; continue
            if t in seen: dup.add(t)
            seen[t] = fi
        print(f.name, len(seen), f"{time.time() - t0:.0f}s", flush=True)
    order = sorted(first, key=lambda t: sha(t, "spin-scale-v2:"))
    M, M2, R = [json.loads((E / p).read_text()) for p in ("sgns_scale_v1/data_manifest.json", "sgns_chain_v1/test2_manifest.json", "meaning_v1/reference_manifest.json")]
    assert h(order[:50]) == M["dev"]["title_sha"] and h(order[50:250]) == M["test"]["title_sha"] and h(order[250:450]) == M2["title_sha"] and h(order[450:]) == R["title_sha"], "old pool not reproduced"
    pool = [t for t in seen if t not in first]; o = sorted(pool, key=lambda t: sha(t, "scale2-C-v1:"))
    dev, test = o[:N_DEV], o[N_DEV:N_DEV + N_TEST]; train = o[N_DEV + N_TEST:]
    assert not (set(dev) | set(test) | set(train)) & (wt2 | set(first)) and not set(train) & (set(dev) | set(test))
    m = dict(rule="sha256('scale2-C-v1:' + casefolded title), ascending: 100 DEV, 300 TEST, rest TRAIN", wt2_titles_excluded=len(wt2), old_pool_excluded=len(first), old_pool_verified=True, pool=len(pool), titles_seen_twice=len(dup),
             dev=dict(articles=len(dev), title_sha=h(dev)), test=dict(articles=len(test), title_sha=h(test), status="reserved: never tokenised, never scored"), train=dict(articles=len(train), title_sha=h(train)))
    (HERE / "split.json").write_text(json.dumps(dict(skip_old=sorted(first), dev=dev, test=test, train=train))); (HERE / "manifest_split.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m, indent=1), f"{time.time() - t0:.0f}s")


if __name__ == "__main__": main()
