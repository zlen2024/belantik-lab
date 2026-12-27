"""Truncated real THRML training with chain2 (cheap schedule) against surrogate and exact, same data. argv: D lr limit seed what..."""
import sys, time; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
import sur, chain2 as Q, numpy as np
D, lr, lim, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SP = {24: (128, 64, -.0026, .88, 2.92), 48: (128, 64, -.0004, .723, 2.64)}[D]
for a in sys.argv[5:]:
    t = time.time()
    if a == "real": E, i = Q.train(sur.z["fit_pairs"], sur.z["noise"], [(seed, lr)], D, limit=lim, log=lambda *q, **k: None); np.save(f"../../../.tmp/tracks2/E/real_D{D}_{lr}_{lim}_s{seed}.npy", E)
    else: E = sur.train(D, 600_000, lr, None if a == "exact" else SP, seeds=(seed,), limit=lim)
    print(f"D={D} lr={lr} first {lim} updates seed {seed} {a}: gain {sur.gain(E[0], False):.4f} |emb| {np.abs(E).mean():.4f} sec {time.time() - t:.0f}", flush=True)
