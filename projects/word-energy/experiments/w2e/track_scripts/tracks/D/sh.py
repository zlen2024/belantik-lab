import json,sys,collections
R=collections.defaultdict(dict)
for f in sys.argv[1:]:
    for l in open(f):
        d=json.loads(l); c={k:v for k,v in d["cf"].items() if k not in("av","seed")}
        for a,v in d["r"].items(): R[json.dumps(c)+" "+a][d["cf"].get("seed",0)]=v+[d["rms"]]
rows=[]
for k,s in R.items():
    n=len(s); A=sum(v[0] for v in s.values())/n; B=sum(v[1] for v in s.values())/n; rows.append((A,B,n,k,[v[0] for v in s.values()]))
for r in sorted(rows,key=lambda r:-(r[0]+r[1]))[:45]: print("A %.4f B %.4f n%d %s %s"%r)
