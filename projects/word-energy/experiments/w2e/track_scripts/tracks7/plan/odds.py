"""Rough odds from published numbers in result.json only (no vector is scored)."""
import json,numpy as np
A=json.load(open("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/experiments/w2e/sim9_v2/result.json",encoding="utf8"))["all"]; m=A["mean"]; S=[s for s in m["v4"] if s!="mean9"]
v=lambda n:np.array([m[n][s] for s in S]); bar=np.max([v(n) for n in("v4","v4, centred","Google News","Google News, centred")],0); sp,te=v("soft spin THRML"),v("teacher")
sd=np.array([np.std(A["per_seed"]["soft spin THRML"][s],ddof=1) for s in S])/3**.5; se=np.array([np.diff(A["versus"]["soft spin THRML"]["teacher"][s]["ci_pair"])[0]/3.92 for s in S])
print("bar",dict(zip(S,bar.round(2)))); print("spin-bar",(sp-bar).round(2),"teacher-bar",(te-bar).round(2)); need=(bar-sp)/(te-sp); print("fraction of the way to the teacher at which the sign changes",dict(zip(S,need.round(2))))
r=np.random.default_rng(0); n=200000
for tau in(.5,1.):
  print("random change per set =",tau,"x SE of spin - teacher")
  for f in(0,.25,.5,.75):
    print(" f",f,[(g,round(100*float((sp+f*(te-sp)+g+r.normal(size=(n,9))*np.hypot(sd,tau*se*max(f,.25) if g==0 else tau*se)>bar).all(1).mean()),1)) for g in(0,1,2,3,5)])
