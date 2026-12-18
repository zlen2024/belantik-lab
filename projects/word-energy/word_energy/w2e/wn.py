"""WordNet 3.0 synonym panel and vocabulary-coverage audit (prereg notes/W2E_VOCAB_COVERAGE_PREREG.md).

Panel rules do not depend on vocabulary size. Counts come from the 450 FIT articles only (the 150 dev articles
and SemCor/holdout are never read). No training here.
"""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from word_energy.w2e import data as D

ROOT = Path(__file__).resolve().parents[2]
WN_DIR = ROOT / "data/wordnet3"
WN_TAR = WN_DIR / "WNdb-3.0.tar.gz"
ALPHA = re.compile(r"^[a-z]+$")
SALT = "w2e-vocabcov-2026|"
DEMO = ("bank", "rock", "spring", "music")
ANCHOR_MIN_COUNT = 20      # anchor must be learnable in FIT
N_PER_TERTILE = 20
SIZES = (2000, 5000, 10000, 20000)
POS_FILES = ("data.noun", "data.verb", "data.adj", "data.adv")


def sha_file(p: Path) -> str:
    return D.sha_file(p)


def parse_wordnet(tar_path: Path = WN_TAR):
    """Return synsets: list of (pos, offset, [lemmas lowercased, as stored]). Lemmas keep underscores; filtered later."""
    syn = []
    with tarfile.open(tar_path) as t:
        for pos_file in POS_FILES:
            member = next(m for m in t.getmembers() if m.name.endswith("dict/" + pos_file))
            for line in t.extractfile(member).read().decode("utf-8").splitlines():
                if line.startswith("  "):
                    continue
                f = line.split()
                n = int(f[3], 16)
                words = [re.sub(r"\(.*\)$", "", f[4 + 2 * i]).lower() for i in range(n)]
                syn.append((pos_file.split(".")[1], f[0], words))
    return syn


def lemma_synonyms(synsets):
    """lemma -> sorted single-word alphabetic synonyms over all senses (self excluded); lemma -> n_synsets."""
    syns = defaultdict(set)
    nsyn = Counter()
    for _, _, words in synsets:
        ok = [w for w in dict.fromkeys(words) if ALPHA.match(w)]
        for w in ok:
            nsyn[w] += 1
            syns[w].update(x for x in ok if x != w)
    return {w: sorted(s) for w, s in syns.items() if s}, nsyn


def fit_counts():
    docs = D.parse_articles()
    train_docs, _ = D.split_articles(docs)
    raw, _ = D.token_stream(train_docs)
    return Counter(w for w in raw if w != "<s>")


def build_panel(syns, nsyn, counts):
    pool = [a for a, g in syns.items() if counts[a] >= ANCHOR_MIN_COUNT and a not in DEMO and any(counts[w] >= 1 for w in g)]
    pool.sort(key=lambda a: (counts[a], a))
    n = len(pool)
    terc = [pool[: n // 3], pool[n // 3: 2 * n // 3], pool[2 * n // 3:]]
    key = lambda a: hashlib.sha256((SALT + a).encode()).hexdigest()
    panel = []
    for t, grp in enumerate(terc):
        for a in sorted(grp, key=key)[:N_PER_TERTILE]:
            panel.append({"anchor": a, "tertile": t, "gold": syns[a], "n_synsets": nsyn[a], "fit_count": counts[a]})
    return panel, {"pool_size": n, "tertile_sizes": [len(x) for x in terc], "panel_size": len(panel), "salt": SALT,
                   "anchor_min_count": ANCHOR_MIN_COUNT, "demo_excluded": list(DEMO)}


def coverage(panel, counts, sizes=SIZES, min_count=D.MIN_COUNT):
    ranked = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    out = {"n_types_min_count": len(ranked), "min_count": min_count, "sizes": {}}
    tot_gold = sum(len(p["gold"]) for p in panel)
    for V in sizes:
        if V > len(ranked):
            out["sizes"][str(V)] = {"available": False, "reason": f"only {len(ranked)} types with count >= {min_count}"}
            continue
        vocab = set(ranked[:V])
        thr = counts[ranked[V - 1]]
        cov_g = sum(1 for p in panel for w in p["gold"] if w in vocab)
        an_in = [p for p in panel if p["anchor"] in vocab]
        elig = [p for p in an_in if any(w in vocab for w in p["gold"])]
        gold_in = [counts[w] for p in panel for w in p["gold"] if w in vocab]
        gold_in = np.array(gold_in) if gold_in else np.array([0])
        in_corpus = sum(1 for p in panel for w in p["gold"] if counts[w] >= 1)
        cov_pair = [sum(1 for w in p["gold"] if w in vocab) / len(p["gold"]) for p in elig]
        out["sizes"][str(V)] = {
            "available": True, "min_count_at_V": int(thr),
            "gold_total_orig": tot_gold, "gold_in_vocab": cov_g, "gold_coverage_orig": cov_g / tot_gold,
            "gold_seen_in_fit_total": in_corpus, "gold_coverage_of_seen": cov_g / max(1, in_corpus),
            "anchors_in_vocab": len(an_in), "anchors_eligible": len(elig),
            "eligible_per_tertile": [sum(1 for p in elig if p["tertile"] == t) for t in range(3)],
            "mean_per_anchor_coverage_eligible": float(np.mean(cov_pair)) if cov_pair else float("nan"),
            "gold_count_in_vocab_median": float(np.median(gold_in)), "gold_count_in_vocab_p10": float(np.quantile(gold_in, .1)),
            "gold_lt20_frac": float((gold_in < 20).mean()), "gold_lt50_frac": float((gold_in < 50).mean()),
        }
    return out
