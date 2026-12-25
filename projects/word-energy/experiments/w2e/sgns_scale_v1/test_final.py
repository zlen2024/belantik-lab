"""Scores TEST ONCE (TEST-A and TEST-B). Refuses to run if the lock exists, an arm is missing, or a chosen lr is at a grid edge.
The lock is written before the first TEST score; no score is printed before the result file exists."""
import hashlib, json
from pathlib import Path
import numpy as np
import evaluate as E, pick
HERE = Path(__file__).resolve().parent; OUT, LOCK = HERE / "test_result.json", HERE / "test_opened.lock"; assert not OUT.exists() and not LOCK.exists(), "TEST already opened"
ch, T = json.loads((HERE / "lr_choice.json").read_text()), pick.table(); W8 = lambda a, D: f"{a}_D{D}" + ("" if a == "w2v" else "_K0.5_J1.0")
arms = {f"{a}_D{D}": (W8(a, D), W8(a, D), .5) for D in (8, 16, 32, 64) for a in ("w2v", "wheel")} | {f"sampled_D{D}": (W8("sampled", D),) * 2 + (.5,) for D in (8, 32, 64)}
arms["sampled_K0_D32"] = ("sampled_D32_K0.0_J1.0",) * 2 + (0.,)
for D in (8, 32):
    arms[f"blind_D{D}"] = (f"blind_D{D}_K0.5_J1.0",) * 2 + (.5,); arms[f"K0_D{D}"] = (f"wheel_D{D}_K0.0_J1.0",) * 2 + (0.,); arms[f"own_D{D}"] = (f"wheel_D{D}_K0.5_J1.0_own",) * 2 + (.5,)
    for a in ("wheel", "sampled"):                                      # controls use the lr of the arm they control
        arms[f"{a}_shuffled_D{D}"] = (f"{a}_D{D}_K0.5_J1.0_shuf", W8(a, D), .5); arms[f"{a}_J0_D{D}"] = (f"{a}_D{D}_K0.5_J0.0", W8(a, D), .5)
miss = [k for k, (t, l, _) in arms.items() if t not in T or l not in ch or set(T[t].get(ch[l]["lr"], {})) != {0, 1, 2}]; assert not miss, miss
edge = [k for k, (t, l, _) in arms.items() if ch[l]["edge"]]; assert not edge, f"lr at grid edge: {edge}"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
used = {f"runs/many/{T[t][ch[l]['lr']][s][0]}" for t, l, _ in arms.values() for s in range(3)}
H = {f: sha(HERE / f) for f in sorted(used | {"runs/data.npz", "lr_choice.json", "rw.py", "rw_fast.py", "train_many.py", "evaluate.py", "pick.py", "test_final.py", "../../../notes/W2E_SCALE_PROTOCOL.md"})}
LOCK.write_text(json.dumps(H, indent=1)); R, W = {}, {}
for k, (t, l, K) in arms.items():
    lr = ch[l]["lr"]; r = [E.evaluate(pick.emb(T[t][lr][s]), "w2v" if k.startswith("w2v") else "wheel", "test", K=K) for s in range(3)]; doc = r[0]["doc"]
    for p, n in ((0, "A"), (1, "B")):
        m = doc % 2 == p; W[k, n] = np.mean([x["win"][m] for x in r], 0); R[f"{k}|{n}"] = dict(gain=float(W[k, n].mean() - .5), seeds=[float(x["win"][m].mean() - .5) for x in r])
    print("scored", k, flush=True)
docs = {"A": doc[doc % 2 == 0], "B": doc[doc % 2 == 1]}
def ratio(a, b, n): x, y = R[f"{a}|{n}"], R[f"{b}|{n}"]; return dict(ratio=x["gain"] / y["gain"], ci95=E.boot_ratio(W[a, n], W[b, n], docs[n]), per_seed=[p / q for p, q in zip(x["seeds"], y["seeds"])])
def diff(a, b, n, B=2000):
    _, i = np.unique(docs[n], return_inverse=True); k = i.max() + 1; s = np.bincount(i, W[a, n] - W[b, n], k); m = np.bincount(i, minlength=k); j = np.random.default_rng(7).integers(0, k, (B, k)); v = s[j].sum(1) / m[j].sum(1)
    return dict(diff=float((W[a, n] - W[b, n]).mean()), ci95=[float(x) for x in np.percentile(v, (2.5, 97.5))], per_seed=[p - q for p, q in zip(R[f"{a}|{n}"]["seeds"], R[f"{b}|{n}"]["seeds"])])
big = lambda *n: min(R[k]["gain"] for k in n) >= .03            # two gains near zero must not pass as a ratio
good = lambda g: g["ratio"] >= .9 and g["ci95"][0] >= .85 and min(g["per_seed"]) >= .8
G6 = {f"D{D}": ratio(f"wheel_D{D}", f"w2v_D{D}", "A") for D in (8, 16, 32, 64)}; G7 = ratio("sampled_D8", "wheel_D8", "A"); G8 = {f"D{D}": ratio(f"sampled_D{D}", f"wheel_D{D}", "B") for D in (32, 64)}; G9 = diff("wheel_D32", "K0_D32", "A"); G9s = diff("sampled_D32", "sampled_K0_D32", "B")
extra = {f"sampled/w2v D{D} {n}": ratio(f"sampled_D{D}", f"w2v_D{D}", n) for D, n in ((8, "A"), (32, "B"), (64, "B"))}
ctl = {k: v["gain"] for k, v in R.items() if "shuffled" in k or "J0" in k}
ok = dict(G6=all(g["ratio"] >= .9 and min(g["per_seed"]) >= .8 for g in G6.values()) and big(*(f"{a}_D{D}|A" for a in ("wheel", "w2v") for D in (8, 16, 32, 64))) and G6["D8"]["ci95"][0] >= .85, G7=good(G7) and big("wheel_D8|A"), G8_D32=good(G8["D32"]) and big("wheel_D32|B"), G8_D64=good(G8["D64"]) and big("wheel_D64|B"),
          G9_exact=G9["ci95"][0] > 0 and min(G9["per_seed"]) > 0, G9_sampled=G9s["ci95"][0] > 0 and min(G9s["per_seed"]) > 0, readout_needed=R["blind_D8|A"]["gain"] <= .5 * R["wheel_D8|A"]["gain"], controls=max(map(abs, ctl.values())) <= .01)
res = dict(G6=G6, G7=G7, G8=G8, G9=G9, G9_sampled=G9s, sampled_over_w2v=extra, controls=ctl, K0_D8=diff("wheel_D8", "K0_D8", "A"), passed=ok); OUT.write_text(json.dumps(dict(sha256=H, lr={k: ch[l]["lr"] for k, (_, l, _) in arms.items()}, arms=R, **res), indent=1)); print(json.dumps(res, indent=1))
