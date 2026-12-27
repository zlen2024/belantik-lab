"""mean over all runs (seed x noise key) of (A+B)/2 per config, by option and arm"""
import json,sys,collections
R=collections.defaultdict(list); seen=set()
for f in sys.argv[1:]:
    for l in open(f):
        d=json.loads(l); c=dict(d["cf"]); a=c.pop("av",0); s=(c.pop("seed",0),c.pop("nk",0))
        for k,v in d["r"].items():
            if c.get("shape")!="const" and k!="last": continue
            key=(json.dumps(c,sort_keys=True),k,s)
            if key in seen: continue
            seen.add(key); R[key[:2]].append((s,sum(v)/2,v[0],v[1]))
import numpy as np
for (c,k),v in sorted(R.items(),key=lambda x:(json.loads(x[0][0])["arm"],-np.mean([y[1] for y in x[1]]))):
    c=json.loads(c); arm=c.pop("arm"); x=np.array([y[1] for y in v]); print(f"{arm:5s} {x.mean():.4f} sd {x.std(ddof=1) if len(x)>1 else 0:.4f} n{len(x)}", {q:np.round(np.mean([y[1] for y in v if y[0][0]==q]),4).item() for q in sorted({y[0][0] for y in v})}, c, k if k!="last" else "")
