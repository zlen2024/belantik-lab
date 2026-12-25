"""python run.py lr ARM D      choose lr on the new DEV (mean of 3 seeds), extend the grid while the best is at an edge
python run.py ablate D         K=0, own error, J=0, shuffled contexts at the chosen lr (K=0 and own error get their own lr)
python run.py sampled D [parallel]   THRML-only arm: lr on DEV with seed 0 (exact lr and two points below), then seeds 1-2
Writes runs/<name>.npz and lr_<arm>_D<D>.json. Never touches TEST."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import train as T, evaluate as E, rw
HERE = Path(__file__).resolve().parent
GRID = [.05, .07, .1, .14, .2, .28, .4, .56, .8, 1.12, 1.6]


def choose(arm, D, tag, **kw):
    f = HERE / f"lr_{tag}_D{D}.json"
    if f.exists():
        return json.loads(f.read_text())
    lo, hi = (2, 6) if arm == "w2v" else (2, 8); res = {}; keep = {}
    def point(i):
        lr = GRID[i]; g = []
        for s in range(3):
            emb, info = T.train(arm, D, lr, s, **kw); keep[lr, s] = emb, info
            g.append(E.evaluate(emb, arm, "dev", K=kw.get("K", .5))["auc"] - .5 if np.isfinite(emb).all() else -1.)
        res[lr] = g; print(tag, "D", D, "lr", lr, np.round(g, 4), flush=True)
    for i in range(lo, hi + 1): point(i)
    while True:
        best = max(res, key=lambda k: np.mean(res[k])); i = GRID.index(best)
        if i == lo and lo > 0: lo -= 1; point(lo)
        elif i == hi and hi < len(GRID) - 1: hi += 1; point(hi)
        else: break
    for s in range(3): T.save(*keep[best, s])
    out = dict(tag=tag, arm=arm, D=D, lr=best, dev_gain=res, kw=kw); f.write_text(json.dumps(out, indent=1)); print("CHOSEN", tag, D, best, round(float(np.mean(res[best])), 4), flush=True)
    return out


def sampled(D, par=2):
    """Each run is its own process; finished runs are reused, never overwritten."""
    path = lambda lr, s: T.RUNS / f"wheel_D{D}_s{s}_K0.5_J1.0_sampled_lr{lr}.npz"
    def go(jobs):
        jobs = [j for j in jobs if not path(*j).exists()]
        while jobs:
            now, jobs = jobs[:par], jobs[par:]
            ps = [subprocess.Popen([sys.executable, "train.py", "--arm", "wheel", "--D", str(D), "--lr", str(lr), "--seed", str(s), "--sampled"], stdout=open(T.RUNS / f"log_D{D}_{lr}_{s}.txt", "w")) for lr, s in now]
            assert all(p.wait() == 0 for p in ps)
    dev = lambda lr, s: E.evaluate(np.load(path(lr, s))["emb"], "wheel", "dev")["auc"] - .5
    i = GRID.index(json.loads((HERE / f"lr_wheel_D{D}.json").read_text())["lr"]); idx = [i, i - 1, i - 2]; go([(GRID[k], 0) for k in idx])
    res = {GRID[k]: dev(GRID[k], 0) for k in idx}
    if max(res, key=res.get) == GRID[i]:
        go([(GRID[i + 1], 0)]); res[GRID[i + 1]] = dev(GRID[i + 1], 0)
    lr = max(res, key=res.get); go([(lr, 1), (lr, 2)])
    out = dict(tag="sampled", arm="wheel", D=D, lr=lr, dev_seed0=res, dev_chosen=[dev(lr, s) for s in range(3)]); (HERE / f"lr_sampled_D{D}.json").write_text(json.dumps(out, indent=1)); print(out, flush=True)


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "lr":
        choose(sys.argv[2], int(sys.argv[3]), sys.argv[2])
    elif sys.argv[1] == "sampled":
        sampled(int(sys.argv[2]), *map(int, sys.argv[3:4]))
    else:
        D = int(sys.argv[2]); lr = json.loads((HERE / f"lr_wheel_D{D}.json").read_text())["lr"]
        choose("wheel", D, "wheelK0", K=0.); choose("wheel", D, "wheelown", shared=False)
        for s in range(3):
            T.save(*T.train("wheel", D, lr, s, shuffle=True)); T.save(*T.train("wheel", D, lr, s, J=0.)); rw.J = 1.
    print("seconds", round(time.time() - t))
