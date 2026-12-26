"""from load import dev, metrics.  D = dev(); s = your scores (3200, 30); metrics(D, s)"""
import json, numpy as np; from pathlib import Path; H = Path(__file__).resolve().parent / "runs"
def dev(part="dev"):
    L = lambda f: dict(np.load(H / f"{part}_{f}.npz")); return dict(tr=L("train_x"), ev=L("eval_x"), key=L("eval_key_SCORE_ONLY"), pairs=json.loads((H / f"{part}_pairs_SCORE_ONLY.json").read_text()))
def metrics(D, s, orig=None, boot=2000):
    """s: score of each of the 30 candidates (rows x 30). orig: rows x 2 scores of (true word, other word). Unit = pair; both sides weigh the same."""
    p, q = D["ev"]["pair"], D["key"]["side"]; au = lambda a, b: ((a[:, :, None] > b[:, None]) + .5 * (a[:, :, None] == b[:, None])).mean((1, 2)); R = dict(SENSE=au(s[:, :10], s[:, 10:20]), TOPIC=au(s[:, :10], s[:, 20:])); R["M"] = (R["SENSE"] + R["TOPIC"]) / 2
    if orig is not None: R["AB"] = au(orig[:, :1], orig[:, 1:])
    n = p.max() + 1; g = np.random.default_rng(0).integers(0, n, (boot, n)); out = {}
    for k, v in R.items(): u = np.array([[v[(p == i) & (q == j)].mean() for j in (0, 1)] for i in range(n)]).mean(1); out[k] = (round(float(u.mean()), 4), *np.round(np.quantile(u[g].mean(1), (.025, .975)), 4).tolist()); out[k + "_pairs"] = u
    return out
