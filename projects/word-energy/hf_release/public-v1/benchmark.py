"""Reproduce v1's 60-query WordNet development benchmark from inference files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from time import perf_counter

from sampler import BATCH, WARMUP, SAMPLES, SEED, make_sampler, roots, exact_selector
import numpy as np
from energy_embedding import EnergyEmbedding

ROOT = Path(__file__).resolve().parent
WN_SHA = "658b1ba191f5f98c2e9bae3e25c186013158f30ef779f191d2a44e5d25046dc8"
VOCAB_SHA = "fdd9b9c385aee947949b445175631c6ee063b10abaf11d755a249f4ec60ca8d9"
WEIGHT_SHA = "f52743c3614f2f8f5ab1d8a4c30b39e2c955b5d59496ccc1a79dbff8f26fa8b2"
# Ordered v1 vocabulary IDs. The three rows are the three frequency groups.
ANCHORS = np.array([
    2036, 5301, 3808, 2342, 3189, 9537, 10063, 6638, 4550, 4085, 6121, 3523, 4254, 47551, 4580, 5400, 4407, 3391, 5695, 3269,
    1672, 2996, 1510, 2468, 3248, 3287, 3188, 4028, 4175, 3768, 3108, 2186, 2324, 4105, 2896, 2398, 6201, 1867, 2061, 1273,
    516, 1210, 1141, 289, 492, 743, 678, 1390, 559, 999, 650, 131, 1168, 1280, 251, 27683, 626, 965, 1721, 1212,
])


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"Unexpected SHA-256 for {path.name}. See the benchmark guide.")


def references(path, model):
    check(path, WN_SHA)
    answers = {model.vocab[i]: set() for i in ANCHORS}
    with tarfile.open(path, "r:gz") as archive:
        for pos in ("noun", "verb", "adj", "adv"):
            members = [m for m in archive if m.isfile() and m.name.endswith("dict/data." + pos)]
            if len(members) != 1:
                raise SystemExit("Unexpected WordNet archive layout")
            with archive.extractfile(members[0]) as stream:
                for line in stream:
                    if line.startswith(b"  "):
                        continue
                    fields = line.decode("utf-8").split()
                    lemmas = {re.sub(r"\(.*\)$", "", w).lower()
                              for w in fields[4:4+2*int(fields[3],16):2]}
                    for anchor in answers.keys() & lemmas:
                        answers[anchor].update(w for w in lemmas if w != anchor and re.fullmatch("[a-z]+",w))
    gold = [{model.index[w] for w in answers[model.vocab[i]] if w in model.index} for i in ANCHORS]
    if (len(answers), sum(map(len,answers.values())), sum(map(len,gold))) != (60,476,434) or not all(gold):
        raise SystemExit("Panel mismatch. Expected 60 queries and 434 in-vocabulary references.")
    return gold


def ranking(model, mode):
    h, j, a = (model.weights[k] for k in ("visible_bias", "selector_coupling", "selector_bias"))
    sampler = make_sampler() if mode=="thrml" else None

    def encode(ids):
        if sampler is None:
            x, y, z = (t[ids].astype(np.float64) for t in (h,j,a))
            return roots(x,y,exact_selector(x,y,z))
        pad = np.pad(ids,(0,BATCH-len(ids)),mode="edge")
        p = np.asarray(sampler(h[pad],j[pad],a[pad],pad.astype(np.uint32)))[:len(ids)]
        return roots(h[ids],j[ids],p)

    def transpose(x):
        return np.ascontiguousarray(x.transpose(1,0,2))

    ref_blocks, ref_free = map(transpose, encode(ANCHORS))
    n = len(model.vocab)
    scores = np.empty((len(ANCHORS),n),dtype=np.float64)
    for lo in range(0,n,BATCH):
        ids = np.arange(lo,min(n,lo+BATCH))
        blocks, free = map(transpose, encode(ids))
        def score(q,b):
            bc = q @ b.transpose(0,2,1)
            return np.log(np.clip(bc,1e-30,1.)).sum(axis=0,dtype=np.float64)
        scores[:,lo:lo+len(ids)] = score(ref_blocks,blocks)+score(ref_free,free)
        if lo%(50*BATCH)==0 or lo+len(ids)==n:
            print(f"Scored {lo+len(ids):,}/{n:,}",file=sys.stderr,flush=True)
    if not np.isfinite(scores).all():
        raise SystemExit("Non-finite score")
    scores[np.arange(len(ANCHORS)),ANCHORS] = -np.inf
    ids = np.arange(n)
    return [np.lexsort((ids,-row))[:10] for row in scores]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wordnet",type=Path,required=True,help="Original Princeton WNdb-3.0.tar.gz")
    p.add_argument("--mode",choices=("exact","thrml"),required=True)
    p.add_argument("--eqx",type=Path,help="Load weights from an Equinox checkpoint")
    args = p.parse_args()
    check(ROOT/"vocab.json",VOCAB_SHA)
    check(ROOT/"model.safetensors",WEIGHT_SHA)
    model = EnergyEmbedding(ROOT)
    if args.eqx:
        from equinox_export import load_eqx
        loaded = load_eqx(args.eqx)
        for name in loaded:
            if not np.array_equal(loaded[name], model.weights[name]):
                raise SystemExit(f"Equinox weights differ from v1: {name}")
        model.weights = loaded
    gold = references(args.wordnet,model)
    t = perf_counter()
    order = ranking(model,args.mode)
    elapsed = perf_counter()-t
    rows = []
    for idx,top,valid in zip(ANCHORS,order,gold,strict=True):
        hits = [rank for rank,i in enumerate(top,1) if i in valid]
        rows.append(dict(word=model.vocab[idx],top10=[model.vocab[i] for i in top],
                         reciprocal_rank=1/hits[0] if hits else 0.,recall=len(hits)/len(valid)))
    summary = dict(mode=args.mode, weight_format="eqx" if args.eqx else "safetensors", queries=len(rows), candidates_per_query=len(model.vocab)-1,
                   hits=sum(r["reciprocal_rank"]>0 for r in rows),
                   mrr_at_10=float(np.mean([r["reciprocal_rank"] for r in rows])),
                   recall_at_10=float(np.mean([r["recall"] for r in rows])),
                   ranking_seconds=round(elapsed,3),model_sha256=WEIGHT_SHA)
    summary["hit_at_10"] = summary["hits"]/len(rows)
    if args.mode=="thrml":
        summary.update(seed=SEED,warmup=WARMUP,samples=SAMPLES)
    print(json.dumps({"summary":summary,"per_query":rows},indent=2,allow_nan=False))


if __name__=="__main__":
    main()

