"""Standalone Word2Energy v1 CLI. Run 'python w2e.py --help'."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Word2Energy v1 / THRML CPU")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check weights, vocabulary, graph and THRML selector estimates")
    pair = commands.add_parser("compare", help="Compare two words via THRML")
    pair.add_argument("word")
    pair.add_argument("other")
    top = commands.add_parser("nearest", help="Sample every word and return nearest neighbours")
    top.add_argument("word")
    top.add_argument("--top", type=int, default=10, choices=range(1, 101), metavar="1..100")
    export = commands.add_parser("export", help="Save one word's Ising parameters as NPZ without sampling")
    export.add_argument("word")
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    for name, key in (("model.safetensors", "model_sha256"), ("vocab.json", "vocab_sha256")):
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != cfg[key]:
                parser.error(f"Checksum mismatch for {name}. Download the complete snapshot again.")
    if args.command != "export":
        from sampler import BATCH, SEED, SAMPLES, WARMUP, exact_selector, make_sampler, roots
    from energy_embedding import EnergyEmbedding
    import numpy as np
    model = EnergyEmbedding(ROOT)
    n = len(model.vocab)
    h, j, a = (model.weights[k] for k in ("visible_bias", "selector_coupling", "selector_bias"))
    if (n != 150000 or len(model.index) != n or h.shape != (n,128)
            or j.shape != (n,21,6) or a.shape != (n,21)):
        parser.error("Unexpected model or vocabulary layout.")

    def lookup(text):
        text = text.strip()
        token = text if text in model.index else text.lower()
        if token not in model.index:
            parser.error(f"{text!r} is outside the vocabulary. Try king, queen or cat.")
        return model.index[token]

    if args.command == "export":
        token = model.vocab[lookup(args.word)]
        if args.output.suffix.lower() != ".npz":
            parser.error("Choose a new file ending in .npz")
        with args.output.open("xb") as f:
            np.savez(f, word=token, **model.parameters(token))
        print(json.dumps({"word": token, "output": str(args.output)}))
        return

    qi = lookup(args.word) if args.command != "verify" else 0
    other = lookup(args.other) if args.command == "compare" else None
    sample = make_sampler()

    def selectors(ids):
        padded = np.pad(ids, (0, BATCH-len(ids)), mode="edge")
        return np.asarray(sample(h[padded], j[padded], a[padded], padded.astype(np.uint32)))[:len(ids)]

    fixture = np.arange(BATCH)
    estimate = selectors(fixture)
    rmse = float(np.sqrt(np.mean((estimate-exact_selector(h[fixture],j[fixture],a[fixture]))**2)))
    if not 0 <= rmse < .04:
        parser.error(f"Sampler smoke check failed, selector probability RMSE {rmse}")
    result = dict(backend="THRML CPU", vocab=n, seed=SEED, warmup=WARMUP, samples=SAMPLES,
                  fixture_rmse=rmse, startup_seconds=round(perf_counter()-started,3))
    if args.command == "verify":
        graph = model.pair_ising("king", "queen")
        edges = np.asarray(graph["edges"])
        colors = np.asarray(graph["color"])
        if (edges.shape != (380, 2) or len(colors) != 298 or edges.min() < 0 or edges.max() >= 298
                or np.any(colors[edges[:,0]] == colors[edges[:,1]])):
            parser.error("Invalid pair graph.")
        result.update(verified=True, model_sha256=cfg["model_sha256"], pair_edges=len(edges))
    else:
        t = perf_counter()
        result["word"] = model.vocab[qi]
        ids = np.array([qi,other]) if other is not None else np.r_[qi,np.arange(qi),np.arange(qi+1,n)]
        distances = np.empty(len(ids), dtype=np.float64)
        for start in range(0,len(ids),BATCH):
            rows = ids[start:start+BATCH]
            blocks, free = roots(h[rows],j[rows],selectors(rows))
            if start == 0:
                ref = blocks[0].copy(),free[0].copy()
            d = -np.log(np.clip((blocks*ref[0]).sum(axis=-1),1e-30,1.)).sum(axis=-1,dtype=np.float64)
            d -= np.log(np.clip((free*ref[1]).sum(axis=-1),1e-30,1.)).sum(axis=-1,dtype=np.float64)
            distances[start:start+len(rows)] = d
            if args.command == "nearest" and (start % (25*BATCH) == 0 or start+len(rows) == n):
                print(f"Sampled {start+len(rows):,}/{n:,}",file=sys.stderr,flush=True)
        if not np.isfinite(distances).all():
            parser.error("Non-finite overlap distance.")
        if other is not None:
            d = 0.0 if qi == other else float(distances[1])
            result.update(other=model.vocab[other],distance=d,overlap=float(np.exp(-d)))
        else:
            rank = np.lexsort((ids[1:],distances[1:]))[:args.top]+1
            result.update(candidates=n-1, neighbours=[
                {"word": model.vocab[ids[i]], "distance": float(distances[i])} for i in rank])
        result["inference_seconds"] = round(perf_counter()-t,3)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

