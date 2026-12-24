"""Frozen driver. python run.py lr | step1 | step2-eval   (step2 training runs through train.py)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from evaluate import boot_ratio, evaluate
from train import HERE, init, train
RUNS = HERE / "runs"; SEEDS = (0, 1, 2); N = 600_000


def lr():
    out = {}
    for arm in ("w2v", "exact"):
        J = None if arm == "w2v" else .5; grid = [.025, .05, .1, .2, .4, .8]; r = {}
        def go(x): r[x] = evaluate(train(arm, .5, x, 0, N)[0], J, "dev")["auc"]
        [go(x) for x in grid]; pick = lambda: min(x for x in r if r[x] >= max(r.values()) - .005)
        if pick() == .8: [go(x) for x in (1.6, 3.2)]
        out[arm] = dict(dev_auc=r, lr=pick())
    (HERE / "lr_choice.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def table(embs):       # embs: name -> (list of embeddings, J used for scoring)
    T = {k: [evaluate(e, J, "test") for e in es] for k, (es, J) in embs.items()}; doc = next(iter(T.values()))[0]["doc"]
    return {k: dict(auc=[x["auc"] for x in v], gain=float(np.mean([x["auc"] for x in v]) - .5), auc_noise=[x["auc_noise"] for x in v], loss=[x["loss"] for x in v]) for k, v in T.items()}, {k: np.mean([x["win"] for x in v], 0) for k, v in T.items()}, doc


def step1():
    f = HERE / "step1_result.json"; assert not f.exists(), "TEST already scored"
    c = json.loads((HERE / "lr_choice.json").read_text()); E = {k: [] for k in ("w2v", "exact", "exact_J0")}; secs = {}
    for s in SEEDS:
        for k, arm, J in (("w2v", "w2v", .5), ("exact", "exact", .5), ("exact_J0", "exact", 0.)):
            e, i = train(arm, J, c["w2v" if arm == "w2v" else "exact"]["lr"], s, N); E[k].append(e); secs[k] = i["seconds"]
    np.savez(RUNS / "step1.npz", **{k: np.stack(v) for k, v in E.items()})
    t, w, doc = table(dict(w2v=(E["w2v"], None), exact=(E["exact"], .5), exact_J0=(E["exact_J0"], .5), random=([init(s) for s in SEEDS], .5)))
    R1 = t["exact"]["gain"] / t["w2v"]["gain"]; ci = boot_ratio(w["exact"], w["w2v"], doc)
    v = "inconclusive" if t["w2v"]["gain"] < .03 else "pass" if R1 >= .9 and ci[0] >= .85 and abs(t["exact_J0"]["gain"]) <= .01 else "fail"
    r = dict(lr={k: c[k]["lr"] for k in c}, table=t, R1=R1, R1_ci95=ci, verdict=v, seconds=secs, checkpoint_sha256=hashlib.sha256((RUNS / "step1.npz").read_bytes()).hexdigest())
    f.write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


def step2():
    f = HERE / "step2_result.json"; assert not f.exists(), "TEST already scored"
    z = np.load(RUNS / "step1.npz"); L = lambda J: [np.load(RUNS / f"sampled_J{J}_s{s}.npz")["emb"] for s in SEEDS]
    t, w, doc = table(dict(w2v=(z["w2v"], None), exact=(z["exact"], .5), sampled=(L("0.5"), .5), sampled_J0=(L("0"), .5)))
    per = [(a - .5) / (b - .5) for a, b in zip(t["sampled"]["auc"], t["exact"]["auc"])]; R2 = t["sampled"]["gain"] / t["exact"]["gain"]; ci = boot_ratio(w["sampled"], w["exact"], doc)
    v = "pass" if R2 >= .9 and ci[0] >= .85 and min(per) >= .8 and abs(t["sampled_J0"]["gain"]) <= .01 else "learns_but_below_margin" if R2 >= .5 else "fail"
    r = dict(table=t, R2=R2, R2_ci95=ci, R2_per_seed=per, sampled_over_w2v=t["sampled"]["gain"] / t["w2v"]["gain"], sampled_over_w2v_ci95=boot_ratio(w["sampled"], w["w2v"], doc), verdict=v)
    f.write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    {"lr": lr, "step1": step1, "step2-eval": step2}[sys.argv[1]]()
