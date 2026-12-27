import numpy as np, json
R="../../../experiments/w2e/context_rows_v1/runs/"
Z=[np.load(R+f"spinreal_test2_s{i}_thrml.npz") for i in range(3)];A=[np.load(R+f"spinA_s{i}.npz") for i in range(3)]
rg=np.random.default_rng(12345)
def ci(x,seedre=False):
    x=np.asarray(x);S,N=x.shape;o=[]
    for _ in range(5000):
        i=rg.integers(0,N,N); y=x[rg.integers(0,S,S)] if seedre else x
        o.append(y[:,i].mean())
    return round(x.mean(),4),np.percentile(o,[2.5,97.5]).round(4)
z=lambda k:np.stack([q[k] for q in Z]);a=lambda k:np.stack([q[k] for q in A])
for n,x in dict(B1=z("rows")-.5,B2=z("rows")-z("rows|far"),B3=z("rows")-z("random"),RF=z("random")-z("random|far"),DiD=(z("rows")-z("rows|far"))-(z("random")-z("random|far")),ctx=z("rows")-z("context only")).items(): print(n,ci(x),ci(x,1)[1],x.mean(1).round(4))
print("words rows>.5 (seed mean)",(z("rows").mean(0)>.5).mean())
p,q=a("near")-.5,a("formula")-.5;P,Q=p.mean(0),q.mean(0);N=len(P);b=[]
for _ in range(5000):
    i=rg.integers(0,N,N);b.append(P[i].mean()/Q[i].mean())
print("A1",P.mean()/Q.mean(),np.percentile(b,[2.5,97.5]),"per seed",p.mean(1)/q.mean(1),N)
w={k:np.load(R+f"rword_{k}.npz")["words"] for k in ("dev","test","test2")}
v=np.load(R+"../../sgns_vocab5k_v1/runs/data/vocab.npz")["words"]
rc=np.load(R+"rawc.npz");rw=rc["words"];rs=rw[np.unique(rc["wd"])]
pan=[x for p in("dev","test") for y in json.load(open(R+f"{p}_pairs_SCORE_ONLY.json")) for x in y["words"]]
t=w["test2"];print("n",len(t),len(set(t)),"dev",np.isin(t,w["dev"]).sum(),"test",np.isin(t,w["test"]).sum(),"panel",np.isin(v[t],pan).sum(),"rawc scored",np.isin(t,rs).sum(),v[t[np.isin(t,rs)]],"rawc trained",np.isin(t,rw).sum(),v[t[np.isin(t,rw)]])
m=~np.isin(t,rw); print("without RAW-C words",{k:round((z(k)[:,m]).mean()-.5,4) for k in("rows","rows|far","random","context only")})
z2=np.load(R+"rword_test2.npz");z1=np.load(R+"rword_test.npz");print({k:z2[k].shape for k in z2.files})
hs=lambda q:set(map(bytes,np.c_[q["left"],q["right"]].astype(np.int64)));print("shared eval windows test/test2",len(hs(z1)&hs(z2)),len(hs(z2)))
tr=set(map(bytes,z2["ctx"].astype(np.int64)));print("ctx dup with scoring",len(tr&hs(z2)))
for k,i in(("ctx","pair"),("left","ev"),("right","ev"),("far","ev")): print(k,"target inside",int((z2[k]==t[z2[i]][:,None]).any(1).sum()))
