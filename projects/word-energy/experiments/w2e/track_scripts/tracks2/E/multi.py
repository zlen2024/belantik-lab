"""Many surrogate/real runs per slot; resumes from multi.jsonl; stops at 235 s."""
import sys, time, json, os; T0 = time.time(); sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
import sur, chain2 as Q, numpy as np
O = "../../../.tmp/tracks2/E/multi.jsonl"; done = {json.loads(l)["key"] for l in open(O)} if os.path.exists(O) else set()
C24, C48 = (128, 64, -.0026, .88, 2.92), (128, 64, -.0004, .723, 2.64); left = 0; last = 40
for l in open("../../../.tmp/tracks2/E/tasks.txt"):
    k = l.strip()
    if not k or k in done: continue
    kind, D, pos, lr, seeds, lim = k.split(); D, pos, lr, lim = int(D), int(pos), float(lr), int(lim) or None; seeds = tuple(map(int, seeds.split(",")))
    if time.time() - T0 + last > 235: left += 1; continue
    t = time.time(); sp = dict(exact=None, w2v="w2v", C=C24 if D == 24 else C48, cur=(1024, 512, .0015, .984, 8.35) if D == 24 else (1024, 512, -.003, .92, 7.15)).get(kind)
    if kind == "real": E = np.concatenate([Q.train(sur.z["fit_pairs"], sur.z["noise"], [(s, lr)], D, limit=lim, positives=pos, log=lambda *a, **q: None)[0] for s in seeds])
    else: E = sur.train(D, pos, lr, sp, seeds=seeds, limit=lim)
    g = [sur.gain(e, kind == "w2v") for e in E]; last = max(last, time.time() - t)
    print(k, "%.4f" % np.mean(g), [round(x, 4) for x in g], "%.0fs" % (time.time() - t), flush=True); open(O, "a").write(json.dumps(dict(key=k, gains=g)) + "\n")
print("LEFT", left)
