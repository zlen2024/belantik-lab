"""Replay of the documented exact-gradient arm (own, K=1.25, lr .2, seed 0, same pairs) with snapshots, only so the video can show real learning.
Writes nothing inside the experiment folder. Run with the project .venv."""
import sys, time; from pathlib import Path; import numpy as np
W = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(W / "experiments/w2e/sgns_vocab5k_v1")); O = Path(__file__).resolve().parents[1] / "build/snap"
import big; from pipe import Pairs, dev_set
P = Pairs(5000); d, neg, _ = dev_set(5000); d, neg = d[:12000], neg[:12000]; part = O / "part.npz"; i = dict(arm="own", K=1.25, D=48, step=.2); t = time.time()
for q in (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 117):
    if q == 0: e = np.random.default_rng([0, 1]).normal(0, .1, (2, 5000, 48)).astype(np.float32)
    else: e = big.train(P, "own", [0], 1.25, .2, part=part, limit=q)[0][0]
    g = float(big.auc(e, i, d, neg).mean()); np.savez(O / f"q{q:03d}.npz", e=e, gain=g); print(q, round(g, 4), round(time.time() - t), "s", flush=True)
