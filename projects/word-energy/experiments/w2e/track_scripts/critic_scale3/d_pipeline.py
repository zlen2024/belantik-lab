"""Runs the REAL pick.py and test_final.py source in a temp folder with synthetic embeddings and synthetic data. No real file is read except the code."""
import sys, json, shutil, subprocess, os, tempfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[1]/"experiments/w2e/sgns_scale_v1"; mode=sys.argv[1]
S=HERE/f"sandbox_{mode}"; shutil.rmtree(S,ignore_errors=True); E=S/"projects/word-energy/experiments/w2e/sgns_scale_v1"; (E/"runs/many").mkdir(parents=True); (S/"projects/word-energy/scripts").mkdir()
for f in ("pick.py","test_final.py","evaluate.py","rw.py","train.py","blocks.py","graphs.py","periodic_c4_L3.json"): shutil.copy(EXP/f,E/f)
shutil.copy(EXP.parents[2]/"scripts/w2e_z1_layout.py",S/"projects/word-energy/scripts/")
r=np.random.default_rng(0); V=1000; true=r.normal(0,.6,(V,8)); d={}
for sp,n in (("dev",4000),("test",8000)):
    a=r.integers(0,V,n); c=r.integers(0,V,(n,30)); s=(true[a][:,None]*true[c]).sum(-1); b=c[np.arange(n),(s+r.gumbel(size=s.shape)*6).argmax(1)]
    d|={f"{sp}_pairs":np.stack([a,b],1),f"{sp}_neg":r.integers(0,V,(n,5)),f"{sp}_doc":np.sort(r.integers(0,40,n))}
np.savez(E/"runs/data.npz",**d)
def emb(q,D,rng): e=np.zeros((2,V,D)); e[:,:,:8]=q*true; return (e+rng.normal(0,.25,e.shape)).astype(np.float32)
sg={"good":dict(w2v=1,wheel=1,sampled=1),"negative":dict(w2v=-1,wheel=-1,sampled=-1),"nan":dict(w2v=1,wheel=1,sampled=1)}[mode]
def put(arm,D,K=.5,J=1.,shuf=False,own=False,lrs=(.14,.2,.28)):
    cf=[[s,l] for l in lrs for s in range(3)]; es=[]
    for s,l in cf:
        q=0. if shuf or J==0 else sg[arm]*(1. if l==.2 else .7); e=emb(np.array([1,q])[:,None,None] if q<=0 else 1.,D,np.random.default_rng([s,D,int(l*100),len(arm)]))
        if q>0 and l!=.2: e+=np.random.default_rng(s).normal(0,.6,e.shape).astype(np.float32)
        if mode=="nan" and arm=="sampled" and D==8 and l==.2 and s==1: e[1,::2]=np.nan
        es.append(e)
    n=f"{arm}_D{D}_K{K}_J{J}"+"_shuf"*shuf+"_own"*own; np.savez(E/f"runs/many/{n}.npz",emb=np.stack(es)); (E/f"runs/many/{n}.json").write_text(json.dumps(dict(configs=cf,arm=arm,D=D,K=K,J=J,shuffle=shuf,shared=not own)))
for D in (8,16,32,64): put("w2v",D); put("wheel",D)
for D in (8,32,64): put("sampled",D)
for D in (8,32):
    put("wheel",D,K=0.); put("wheel",D,own=True)
    for a in ("wheel","sampled"): put(a,D,shuf=True); put(a,D,J=0.)
env=dict(os.environ,OMP_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
for f in ("pick.py","test_final.py"):
    p=subprocess.run([sys.executable,f],cwd=E,env=env,capture_output=True,text=True); print("==",f,"exit",p.returncode); print(p.stdout[-2600:] if f=="test_final.py" else p.stdout[:1500]); print(p.stderr[-600:])
if (E/"test_result.json").exists():
    j=json.loads((E/"test_result.json").read_text()); print("PASSED",j["passed"],"gains",{k:round(v["gain"],3) for k,v in j["arms"].items() if k.endswith("A")})
