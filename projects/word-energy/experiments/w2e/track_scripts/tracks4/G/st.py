import sys,numpy as np; from pathlib import Path
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parent/"C")); from load import dev,metrics
D=dev(); g=np.random.default_rng(0).integers(0,100,(4000,100)); L={f.stem[3:]:metrics(D,np.load(f),boot=10) for f in H.glob("sc_*.npy") if np.load(f,mmap_mode="r").shape[0]==3200}; T=dict(np.load(H/"tg.npz"))
q=lambda n:np.stack([L[n]["SENSE_pairs"],L[n]["TOPIC_pairs"]],1)
def ci(n,a,b): 
    for k,x in (("M",(a-b).mean(1)),("SENSE",(a-b)[:,0])): m=x[g].mean(1); print(f"{n:52s} {k:5s} {x.mean():+.3f} [{np.quantile(m,.025):+.3f},{np.quantile(m,.975):+.3f}]")
S={p:[q(f"{p}{i}") for i in range(3) if f"{p}{i}" in L] for p in ("lad","sh","vec","int")}
for p,v in S.items():
    if v: print(p,len(v),"seeds SENSE/TOPIC",np.mean(v,(0,1)).round(3),"M",np.mean(v).round(3),"per seed M",[round(float(x.mean()),3) for x in v])
lad=np.mean(S["lad"],0)
for n in ("sh","vec","int"):
    if S[n]: ci("ladder - "+n+" (seed mean)",lad,np.mean(S[n],0)); [ci(f"   seed {i}",S["lad"][i],S[n][i]) for i in range(min(3,len(S[n])))]
if "shuf0" in L: ci("ladder s0 - trained on shuffled context",S["lad"][0],q("shuf0"))
for n in T: ci("ladder - "+n,lad,T[n])
