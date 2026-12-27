import json,collections
R=collections.defaultdict(dict)
for f in ("res.jsonl","sur.jsonl"):
    for l in open(f):
        r=json.loads(l); q=r["job"].split(); R[(q[0],int(q[1]),q[4],q[5],q[6] if len(q)>6 else "exact")].setdefault(q[2],{})[q[3]]=r["gain"]
for k,v in sorted(R.items(),key=lambda x:(x[0][2:],x[0][0],x[0][1])): print(*k,"|"," ; ".join(f"lr{l}: "+",".join(f"{g:.4f}(s{s})" for s,g in sorted(d.items())) for l,d in v.items()))
