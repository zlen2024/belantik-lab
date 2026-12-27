import sys,hashlib; from pathlib import Path; X_=Path(__file__).resolve().parents[3]/"experiments/w2e/context_rows_v1"; sys.path.insert(0,str(X_)); sys.argv=["spinpick.py","test","0"]
from spinpick import *
rg=np.random.default_rng(5)
def ci(x): x=np.asarray(x); g=rg.integers(0,x.size,(10000,x.size)); return round(float(x.mean()),4),np.percentile(x[g].mean(1),(2.5,97.5)).round(4)
Z=[np.load(RUN/f"spinA_s{i}.npz") for i in range(3)]; Ev=[np.load(RUN/f"eval_test_s{i}.npz") for i in range(3)]
s=SP("test",0); P=s.P; h=P.has
for sd in range(3):
    if sd: s=SP("test",sd)
    ex=lambda A,B,i,j: ro.exact(A,B,i,j); cos=lambda A,B,i,j: np.einsum("nd,nd->n",A[i],B[j])
    for nm,rd in (("exact read",ex),("plain dot, no spin",cos)):
        d_=s.pick(P.CW,rd,np.zeros(P.NP)); S,_=s.cands((d_<0).astype(int),rd); m,t=stats(P,S); print(sd,nm,"true",round(t.mean(),4),"M",round(m.mean(),4),"SENSE/TOPIC",m.mean(0).round(3))
        if sd==0 and nm=="exact read": keep=m.mean(1)
    print("  THRML true",Z[sd]["near"].mean().round(4),"formula",Z[sd]["formula"].mean().round(4),"two vectors spin/pca true",[round(float(Ev[sd][k+"|true"][h].mean()),4) for k in("two vectors spin","two vectors pca48")],flush=True)
f=lambda k,i: (lambda x:x[h].mean(1) if x.shape[0]==P.NP else x.mean(1))(Ev[i][k])
one=f("sampled one K1.25|M rows",0); print("M: spin read s0 - one row s0",ci(Z[0]["near|M"]-one)); print("M: spin read - soft formula, 3 seeds",ci(np.mean([Z[i]["near|M"]-f("sampled K1.25|M rows",i) for i in range(3)],0)))
print("true: spin read - two vectors spin",ci(np.mean([Z[i]["near"]-Ev[i]["two vectors spin|true"][h] for i in range(3)],0)),"pca",ci(np.mean([Z[i]["near"]-Ev[i]["two vectors pca48|true"][h] for i in range(3)],0)))
for k in ("sampled K1.25|M rows","sampled one K1.25|M rows","pca48|M two","spin|M two","pca48|M add"): print(k,"SENSE/TOPIC",Ev[0][k][h].mean(0).round(3))
hs=lambda w:int(hashlib.sha256(("rword-v1:"+w).encode()).hexdigest()[:12],16)
J=[w for p in("dev","test") for x in json.loads((RUN/f"{p}_pairs_SCORE_ONLY.json").read_text()) for w in x["words"]]+list(json.loads((H.parents[2]/".tmp/tracks4/E/prereg.json").read_text())["words"]); ban=set(J)|{str(words[i]) for p in("dev","test","test2") for i in np.load(RUN/f"rword_{p}.npz")["words"]}|{str(words[i]) for i in np.load(RUN/"rawc.npz")["words"] if i<V}
L=[i for i in range(300,V) if ok[i] and str(words[i]) not in ban and len(str(words[i]))>2]; print("unused words, hash share dev/test",sum(hs(str(words[i]))%100<25 for i in L),sum(hs(str(words[i]))%100>=25 for i in L)); print("V with teacher",ok.sum(), "median count unused",np.median(cnt[L]))
z=np.load(RUN/"rword_test2.npz"); D_=set(map(bytes,z["ctx"].astype(np.int64))); q=np.c_[z["left"],z["right"]].astype(np.int64); dup=np.array([bytes(r) in D_ for r in q]); print("dup windows",dup.sum(),"words",len(set(z["ev"][dup])))
