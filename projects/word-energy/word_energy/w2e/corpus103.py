"""WikiText-103 train (WT2-train articles excluded) token counts and vocabulary coverage. No SemCor/holdout/eval keys."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from word_energy.w2e import data as D, wn

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data/wikitext103"
FILES = ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet")
GRID = (5000, 10000, 20000, 30000, 50000, 75000, 100000, 150000)
MIN_COUNT = 5


def articles():
    """Yield (title_casefold, rows) for every WT103 train article (heading '= T =' between blank rows)."""
    cur = None
    for f in FILES:
        rows = pq.read_table(DIR / f, columns=["text"]).column("text").to_pylist()
        for i, row in enumerate(rows):
            m = D.HEAD.match(row)
            if m and 0 < i and i + 1 < len(rows) and not rows[i - 1].strip() and not rows[i + 1].strip():
                if cur is not None:
                    yield cur
                cur = (m.group(1).strip().casefold(), [])
            elif row.strip() and not D.SECTION.match(row) and cur is not None:
                cur[1].append(row)
    if cur is not None:
        yield cur


def wt2_train_titles():
    return {d["title"] for d in D.parse_articles()}


def count_all(exclude: set[str]):
    counts, n_art, n_excl, tok = Counter(), 0, 0, 0
    kept_titles = []
    for title, rows in articles():
        if title in exclude:
            n_excl += 1
            continue
        n_art += 1
        kept_titles.append(title)
        for r in rows:
            w = D.TOK.findall(r.lower())
            counts.update(w)
            tok += len(w)
    h = hashlib.sha256("\n".join(sorted(kept_titles)).encode()).hexdigest()
    return counts, {"articles_kept": n_art, "articles_excluded_wt2_train": n_excl, "tokens": tok, "types": len(counts), "kept_titles_sha256": h}


def grid_coverage(panel, counts, grid=GRID, min_count=MIN_COUNT):
    return wn.coverage(panel, counts, grid, min_count)
