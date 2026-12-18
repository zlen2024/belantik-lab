"""Word2Energy CLI. Run from projects/word-energy:  .venv/Scripts/python.exe scripts/w2e_cli.py <cmd> ...
cmds: build-data | run-arm | select-lr | analyze | query | synth-smoke | bench | log-mlflow
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from word_energy.w2e import data as wdata, experiment as X, model as M, synthetic

DATA_DEFAULT = ROOT / "experiments/w2e/data"
OUT_DEFAULT = ROOT / "experiments/w2e/dev"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build-data"); s.add_argument("--out", type=Path, default=DATA_DEFAULT)
    s = sub.add_parser("run-arm")
    s.add_argument("--arm", required=True, choices=sorted(M.ARMS)); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--lr", type=float, required=True); s.add_argument("--epochs", type=int, default=X.EPOCHS)
    s.add_argument("--data", type=Path, default=DATA_DEFAULT); s.add_argument("--out", type=Path, default=OUT_DEFAULT)
    for name in ("select-lr", "analyze", "log-mlflow"):
        s = sub.add_parser(name); s.add_argument("--data", type=Path, default=DATA_DEFAULT); s.add_argument("--out", type=Path, default=OUT_DEFAULT)
    s = sub.add_parser("query")
    s.add_argument("--run", type=Path, required=True); s.add_argument("--data", type=Path, default=DATA_DEFAULT)
    s.add_argument("--word", required=True); s.add_argument("--cue", action="append", default=[]); s.add_argument("--top", type=int, default=10)
    s = sub.add_parser("synth-smoke"); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("bench"); s.add_argument("--data", type=Path, default=DATA_DEFAULT); s.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)

    if a.cmd == "build-data":
        arrays, manifest, vocab = wdata.build(); wdata.save(arrays, manifest, vocab, a.out)
        print(json.dumps({k: v for k, v in manifest.items() if k != "hashes"}, indent=1)); return 0
    if a.cmd == "synth-smoke":
        return synth_smoke(a.out)
    arrays, manifest, vocab = wdata.load(a.data)
    if a.cmd == "run-arm":
        print(json.dumps(X.run_arm(arrays, manifest, a.out, a.arm, a.seed, a.lr, a.epochs), indent=1)); return 0
    if a.cmd == "select-lr":
        print(json.dumps(X.select_lr(a.out), indent=1)); return 0
    if a.cmd == "analyze":
        sel = json.loads((a.out / "lr_selection.json").read_text())
        r = X.analyze(arrays, manifest, a.out, sel); print(json.dumps({k: r[k] for k in ("H1", "H1_ce_component", "H2", "power_ok", "coverage_ok", "ce_mean_T", "unigram_ce")}, indent=1)); return 0
    if a.cmd == "query":
        p, meta = X.load_params(a.run / "params.npz")
        for w, sc in X.query(p, meta["arm"], vocab, a.word, a.cue, a.top): print(f"{w}\t{sc:.5f}")
        return 0
    if a.cmd == "bench":
        return bench(arrays, a.out)
    if a.cmd == "log-mlflow":
        from word_energy.w2e import tracklog; tracklog.log_all(arrays, manifest, a.out, a.data); return 0


def synth_smoke(out: Path):
    from word_energy.w2e import train as T, evaluate as E, gate
    out.mkdir(parents=True, exist_ok=True)
    arrays, manifest, vocab = synthetic.make_arrays(); wdata.save(arrays, manifest, vocab, out / "data")
    arrays, manifest, vocab = wdata.load(out / "data")  # reload check
    res = {}
    for arm in ("B", "J0", "sgns_u6"):
        s = X.run_arm(arrays, manifest, out / "runs", arm, 17, 0.03, epochs=3, log=lambda *_: None)
        p, meta = X.load_params(X.run_dir(out / "runs", arm, 17, 0.03) / "params.npz")
        again = E.evaluate_arm(arm, p, arrays, T=s["T"])  # re-evaluation from reloaded checkpoint
        assert abs(float(again["ce_doc_T"].mean()) - s["ce_T"]) < 1e-9, "reload re-evaluation mismatch"
        res[arm] = {"ce_T": s["ce_T"], "T": s["T"], "ce_T1": s["ce_T1"]}
    p, meta = X.load_params(X.run_dir(out / "runs", "B", 17, 0.03) / "params.npz")
    res["query_top3"] = X.query(p, "B", vocab, "w0", [], 3); res["query_ctx_top3"] = X.query(p, "B", vocab, "w0", ["w5"], 3)
    res["unigram_ce"] = float(E.unigram_ce(np.log(arrays["f_pair"]), arrays["dev_pairs"], arrays["dev_doc"]).mean())
    res["gate_status"] = {"H1": gate.h1_decision(None, None, None, None, False, False), "note": "integration evidence only"}
    (out / "smoke.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return 0


def bench(arrays, out: Path):
    import jax, jax.numpy as jnp
    from word_energy.w2e import core, train as T
    t = time.perf_counter(); p, h, dt = T.train("B", arrays, 17, 1, 0.01, log=lambda *_: None)
    train_s = dt
    vocab = len(arrays["f_pair"]); J = p["J"]; lam = M.lam_vec(p, 6)
    f = jax.jit(jax.vmap(lambda hv, Jv, w: M.gamma(p) * core.context_score(p["h"][w], J[w], jnp.zeros((0, 6)), jnp.zeros((0, 5)), hv, Jv, lam), in_axes=(0, 0, None)))
    f(p["h"], J, 0).block_until_ready(); t = time.perf_counter()
    for w in range(1000): f(p["h"], J, w % vocab).block_until_ready()
    q_s = time.perf_counter() - t
    res = {"train_100k_pairs_one_epoch_s": train_s, "queries_1000_fullvocab_transfer_s": q_s, "peak_rss_gib": X.peak_rss_gib()}
    (out / "bench.json").parent.mkdir(parents=True, exist_ok=True); (out / "bench.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
