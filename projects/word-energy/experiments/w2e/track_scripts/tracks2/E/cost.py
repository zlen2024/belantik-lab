"""T4 cost model from recorded runs: seconds = updates * N * spin-updates / rate(phase). USD .67/h all-in + 60 s start."""
import json, glob, numpy as np
A = []; y = []; nm = []
for f in sorted(glob.glob("experiments/w2e/sgns_*_v1/runs/many/sampled*.json")):
    j = json.load(open(f)); S = j["schedule"]; D = j["D"]; ch = "chain_v1" in f; M = D // (3 if ch else 4); n = 5 * D + M + (M - 1) * (1 if ch else 2); N = 1536 * len(j["configs"])
    on = (S["warm_on"] + S["S_on"]) * 4 * D * N; off = ((32 if ch else 0) + S["S_off"]) * 4 * D * N; fr = (S["warm_free"] + S["S_free"]) * n * N; sw = S["warm_on"] + S["S_on"] + (32 if ch else 0) + S["S_off"] + S["warm_free"] + S["S_free"]
    if j["J"] == 0: continue
    A.append([(on + off) / 1e9, fr / 1e9, sw]); y.append(j["s_per_update"]); nm.append(f"{'chain' if ch else 'scale'} D{D} n{len(j['configs'])}")
A, y = np.array(A), np.array(y); big = np.array(["D8" not in n for n in nm]); W = 1 / y[big]
x, *_ = np.linalg.lstsq(A[big, :2] * W[:, None], y[big] * W, rcond=None); print("fit without D=8: ns per spin-update clamped %.3f free %.3f -> %.2f / %.2f G/s" % (*x, *(1 / x)))
seen = set()
for n, a, t in zip(nm, A, y):
    if n not in seen: seen.add(n); print(n, "meas %.4f model %.4f total rate %.2f G/s sweeps/s %.0f" % (t, a[:2] @ x, a[:2].sum() / t, a[2] / t))
def usd(D, pos, runs, S, speed=1.):
    """runs = seeds x lrs x arms, sampled. S = (warm_on+S_on, warm_off+S_off, warm+S_free)"""
    M = D // 3; n = 5 * D + 2 * M - 1; s = pos * 6 * runs * ((S[0] + S[1]) * 4 * D * x[0] + S[2] * n * x[1]) / 1e9 / speed; return s, (s + 120) / 3600 * .67
CUR, MID, NEW = (1056, 544, 768), (544, 256, 384), (160, 64, 192)
print("relative cost vs current:", {k: round(usd(24, 6e5, 3, S)[0] / usd(24, 6e5, 3, CUR)[0], 3) for k, S in dict(mid=MID, B256=(288, 128, 192), cheap=NEW, D128_32=(160, 64, 96), E64=(96, 32, 96)).items()})
for tag, D, pos, runs in (("one run", 24, 6e5, 3), ("one run", 48, 6e5, 3), ("small", 24, 1.2e6, 6), ("medium", 48, 2.4e6, 6), ("large", 96, 1e7, 6)):
    print(tag, f"D={D} pos={pos:.1e} runs={runs}", {k: "%.1f h USD %.2f" % (usd(D, pos, runs, S)[0] / 3600, usd(D, pos, runs, S)[1]) for k, S in dict(cur=CUR, mid=MID, cheap=NEW).items()}, "cheap x2 engine %.2f" % usd(D, pos, runs, NEW, 2)[1])
