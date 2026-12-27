import json,sys,pathlib
for l in open(pathlib.Path(__file__).parent/"log.jsonl"):
    d=json.loads(l); b=" ".join(f"{k}={v}" for k,v in d.items() if k in("x","V","V0","per","arm","lr","batch","alpha","seed","sec","mx","ft","total")); print(b,"|"," ".join(f"{k[:9]}={v}" for k,v in d.items() if k.startswith(("hold","r10","rho","dev"))))
