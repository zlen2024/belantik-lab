"""Label-free coverage. substitute_labels and substitutes (annotators' own answers) are skipped token by token: never parsed into objects, never counted."""
import gzip,json,re,sys,hashlib; from pathlib import Path; from collections import Counter; import numpy as np
P=Path(__file__).resolve().parents[3]; raw=gzip.open(P/"data/swords/coinco_dev.json.gz","rt",encoding="utf8").read()
STR=re.compile(r'"(?:[^"\\]|\\.)*"'); BR=re.compile(r'["\[\]{}]')
def skip(s,i):      # end of the JSON value starting at i, without decoding it
    if s[i] not in "[{": return re.compile(r'[,}\]]').search(s,i).start() if s[i]!='"' else STR.match(s,i).end()
    d=0
    while 1:
        m=BR.search(s,i); c=m.group()
        if c=='"': i=STR.match(s,m.start()).end(); continue
        d+=1 if c in "[{" else -1; i=m.end()
        if d==0: return i
def top(s,keep):
    ws=re.compile(r'[\s,:]*'); D=json.JSONDecoder(); i=s.index("{")+1; o={}
    while 1:
        i=ws.match(s,i).end()
        if s[i]=="}": return o
        k,i=D.raw_decode(s,i); i=ws.match(s,i).end()
        if k in keep: o[k],i=D.raw_decode(s,i)
        else: i=skip(s,i); o[k]="SKIPPED"
c=top(raw,("contexts","targets")); print("top keys",{k:(len(v) if v!="SKIPPED" else v) for k,v in c.items()})
w=top(gzip.open(P/"data/swords/swords-v1.1_dev.json.gz","rt",encoding="utf8").read(),("contexts","targets")); print("swords keys",{k:(len(v) if v!="SKIPPED" else v) for k,v in w.items()})
t0=next(iter(c["targets"].values())); print("target fields",list(t0),"extra fields",list(t0.get("extra",{})) if isinstance(t0.get("extra"),dict) else type(t0.get("extra")).__name__); x0=next(iter(c["contexts"].values())); print("context fields",list(x0))
print("swords ctx extra",{k for x in w["contexts"].values() for k in x.get("extra",{})})
z=np.load(P/"experiments/w2e/sgns_vocab5k_v1/runs/data/vocab.npz"); V=5000; rk={x:i for i,x in enumerate(z["words"][:V].tolist())}
TOK=re.compile(r"[a-z]+(?:'[a-z]+)?"); src=lambda x: next(iter({e["masc"]["document_fn"] for e in x.get("extra",[]) if e.get("masc",{}).get("document_fn")}),None)
sid=set(w["contexts"]); ntx={" ".join(TOK.findall(x["context"].lower())) for x in w["contexts"].values()}
BIG=" # ".join(" "+" ".join(re.findall(r"[a-z]+",x["context"].lower()))+" " for x in w["contexts"].values())
def near(x,t):
    f=lambda q: re.findall(r"[a-z]+",q.lower()); o=t["offset"]; return " "+" ".join(f(x[:o])[-4:]+f(t["target"])+f(x[o+len(t["target"]):])[:4])+" " in BIG
swt={(t["context_id"],t["offset"]) for t in w["targets"].values()}; step=Counter(); keep=[]
for t in c["targets"].values():
    x=c["contexts"][t["context_id"]]; s=t["target"].lower(); step["0 all"]+=1
    if t["context_id"] in sid or " ".join(TOK.findall(x["context"].lower())) in ntx: step["  removed: context in SWORDS dev"]+=1; step["  of which the exact SWORDS target"]+=(t["context_id"],t["offset"]) in swt; continue
    if near(x["context"],t): step["  removed: same 4+target+4 words inside a SWORDS context"]+=1; continue
    step["1 context not in SWORDS"]+=1
    if s not in rk: continue
    step["2 surface form in V"]+=1
    if rk[s]<100: continue
    step["3 not a top-100 function word"]+=1
    a=t["offset"]; L=TOK.findall(x["context"][:a].lower())[-8:]+TOK.findall(x["context"][a+len(t["target"]):].lower())[:8]; n=sum(100<=rk.get(q,-1) and q!=s for q in L)
    if n<3: continue
    step["4 >=3 context words"]+=1; keep.append((s,t["context_id"],src(x),str(t.get("pos"))))
for k,v in step.items(): print(f"{k:45s}{v}")
cn=Counter(k[0] for k in keep); print("usable word types",len(cn),"| types with >=2/5/10 contexts",[sum(v>=q for v in cn.values()) for q in (2,5,10)],"| targets in types with >=2",sum(v for v in cn.values() if v>=2)); print("top",cn.most_common(12))
print("pos",Counter(k[3] for k in keep).most_common(6)); d=Counter(k[2] for k in keep); print("source files",len(d),d.most_common(5)); print("unique contexts",len({k[1] for k in keep}))
m=json.loads((P/"experiments/w2e/lexical_v1/manifest.json").read_text())["validation_source_docs"]; print("targets from the 4 source files NOT used for FIT in E1-L",sum(v for k,v in d.items() if k in m), {k:d.get(k,0) for k in m})
ss={y.split(":",1)[0] for x in w["contexts"].values() for y in x.get("extra",{}).get("coinco_ids",[])}; print("targets from source files absent in SWORDS dev",{k:v for k,v in d.items() if k not in ss})
