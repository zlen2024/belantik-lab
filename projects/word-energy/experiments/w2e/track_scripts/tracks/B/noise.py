"""Exact (transfer-matrix) noise of clamped-phase estimators + noise budget of rules, on exact-trained fields and real FIT batches.
PV (hub-count variance x samples) is a measured constant from surrogate.py."""
import sys, numpy as np
D=int(sys.argv[1]); M=D//4; J=1.; T=np.tanh(J); A=np.arctanh(np.sqrt(T))
PV={8:.19,32:.125}[D]**2*32
p=np.load(f"runs/arch_wheel_c4_K0.5_D{D}_lr0.4.npy").astype(float)
z=np.load("../sgns_spin_v1/runs/data.npz"); fit=z["fit_pairs"]; r_=np.random.default_rng(5); B=256; NB=12
import rw, jax.numpy as jnp
sg=lambda x:1/(1+np.exp(-2*x))
def direct(h,g):
    """s-t one edge J, alternating update. variance inflation of mean s and mean t: (1+l)/(1-l) of a 2-state chain."""
    l=(sg(g+J)-sg(g-J))*(sg(h+J)-sg(h-J)); return (1+l)/(1-l)
def med(h,g):
    """s-a-t: returns inflation of mean s by exact lag sum (a is a 2-state chain)."""
    S=np.array([1,1,-1,-1.]); U=np.array([1,-1,1,-1.])
    e=lambda x:x[...,None]
    w=np.stack([np.exp(h*s+g*t+J*s*t) for s,t in zip(S,U)],-1); w/=w.sum(-1,keepdims=True)
    pa=sg(A*(S+U))                                   # P(a=+|s,t)
    ms=(w*S).sum(-1); Ea=(w*(2*pa-1)).sum(-1); Csa=(w*S*(2*pa-1)).sum(-1)-ms*Ea
    ds=np.tanh(h+A)-np.tanh(h-A); ds/=2              # E[s|a]=const+ds*a
    q=lambda a: sum(np.where(s>0,sg(h+A*a),1-sg(h+A*a))*np.where(t>0,sg(g+A*a),1-sg(g+A*a))*sg(A*(s+t)) for s,t in zip(S,U))
    l=q(1)-q(-1); v=1-ms**2
    return 1+2*ds*Csa/(1-l)/v
tot={}
agg=[]
for b in range(NB):
    pos=fit[r_.integers(0,len(fit),B)]; neg=r_.choice(1000,(B,5),p=z["noise"])
    w=np.repeat(pos[:,0],6); x=np.concatenate([pos[:,1:],neg],1).ravel(); lab=np.tile(np.arange(6)==0,B).astype(float)
    h,g=p[0][w],p[1][x]; th,tg=np.tanh(h),np.tanh(g); q=1+T*th*tg; ms,mt=(th+T*tg)/q,(tg+T*th)/q
    P=np.asarray(rw.readout(jnp.asarray(h),jnp.asarray(g),.5,4)).astype(float); r=P-lab
    agg.append((w,x,lab,r,P,th,tg,ms,mt,direct(h,g),direct(g,h),med(h,g),med(g,h)))
cat=lambda i:np.concatenate([a[i] for a in agg]); lab,r,P=cat(2),cat(3),cat(4); on=lab>0
vs,vt=1-cat(7)**2,1-cat(8)**2
print("D",D,"unique centres/contexts per batch",np.mean([len(set(a[0])) for a in agg]),np.mean([len(set(a[1])) for a in agg]),"unique pairs/1536",np.mean([len(set(zip(a[0],a[1]))) for a in agg]))
print("mean r2 pos/neg",(r[on]**2).mean(),(r[~on]**2).mean(),"allocation gain E r2/(E|r|)^2",(r**2).mean()/abs(r).mean()**2,"label-only gain",(r**2).mean()/(((r[on]**2).mean()**.5+5*(r[~on]**2).mean()**.5)/6)**2)
w=(r**2)[:,None]
print("r2-weighted variance factor (infl*var): direct",(w*(cat(9)*vs+cat(10)*vt)).sum()/(w*(vs+vt)).sum(),"mediator",(w*(cat(11)*vs+cat(12)*vt)).sum()/(w*(vs+vt)).sum(), "plain means",cat(9).mean(),cat(11).mean())
SIG=sum((( (a[3][:,None]*(a[7]-a[5]))**2).sum()+((a[3][:,None]*(a[8]-a[6]))**2).sum()) for a in agg)
def noise(on_n,off_n,free,gad,shared,Vp=None):
    """on_n=(pos,neg) effective sample counts, returns noise power / signal power, split"""
    N=np.zeros(3)
    for w,x,lab,r,P,th,tg,ms,mt,ds,dt,m1,m2 in agg:
        vp=PV/free if Vp is None else Vp(P)
        n=np.where(lab>0,*on_n)[:,None]; f=(ds,dt) if gad=="direct" else (m1,m2); vp=np.broadcast_to(vp,r.shape)
        for id_,m,o,fi in ((w,ms,th,f[0]),(x,mt,tg,f[1])):
            N[0]+=(vp[:,None]*(m-o)**2).sum(); N[1]+=((r**2+vp)[:,None]*fi*(1-m*m)/n).sum()
            if shared:
                R=np.bincount(id_,r,1000); V=np.bincount(id_,vp,1000); k=np.bincount(id_,minlength=1000)>0
                N[2]+=((R**2+V)[k][:,None]*(1-np.tanh(p[0 if id_ is w else 1][k])**2)/off_n).sum()
            else: N[2]+=((r**2+vp)[:,None]*(1-o*o)/off_n).sum()
    return N/SIG
nsp=5*D+M+2*(M-1); uw=np.mean([len(set(a[0]))+len(set(a[1])) for a in agg])/1536
def cost(kind,on,off,free,warm=64):   # spin updates per pair
    fr=nsp*(warm+free)
    if kind=="old": return np.array([fr,3*D*(32+on),3*D*(1+off)])
    n=(on[0]+5*on[1])/6; return np.array([fr,4*D*(8+n),uw*D*off])
def show(t,N,c): print(f"{t:46s} noise/signal P {N[0]:.3f} on {N[1]:.3f} off {N[2]:.3f} = {N.sum():.3f} | updates/pair {c.sum():8.0f} {c.round()}")
for S in ((512,128,64),(1024,512,128)): show(f"now {S}",noise((S[0],S[0]),S[1],S[2],"med",False),cost("old",*S))
show("+shared off (1024,256/word,128)",noise((1024,1024),256,128,"med",True),cost("old",1024,0,128)+np.array([0,0,uw*D*256]))
for S in ((128,128),(192,192),(256,64),(192,48),(128,32),(384,96)):
  for F in (64,128): show(f"new direct x2, on {S} off 256/word free {F}",noise((2*S[0],2*S[1]),256,F,"direct",True),cost("new",S,256,F))
# single Bernoulli y (one hub sample) instead of averaged r
show("single y ~ P, on (192,48)",noise((384,96),256,1,"direct",True,Vp=lambda P:P*(1-P)),cost("new",(192,48),256,1))
# exact-likelihood two-phase (own error), independent samples = optimistic lower bound, n samples each phase
S=0;N=0
for w_,x,lb,r1,P1,th,tg,ms,mt,*_ in agg:
    for m,o in ((ms,th),(mt,tg)):
        fr=P1[:,None]*m+(1-P1[:,None])*o; c=np.where(lb[:,None]>0,m,o); N+=((1-fr**2)+(1-c**2)).sum(); S+=((r1[:,None]*(m-o))**2).sum()
print("two-phase free-clamped: noise/signal x n (iid samples, lower bound)",N/S, " -> n for same noise as now(1024..):",N/S/noise((1024,1024),512,128,"med",False).sum())
N=0
for w_,x,lb,r1,P1,th,tg,ms,mt,*_ in agg:
    Pq=(P1*(1-P1))[:,None]
    for m,o in ((ms,th),(mt,tg)):
        fr=P1[:,None]*m+(1-P1[:,None])*o
        v=(P1*(1-P1)**2)[:,None]*(1-2*fr*m+fr**2)+((1-P1)*P1**2)[:,None]*(1-2*fr*o+fr**2)-(Pq*(m-o))**2
        N+=((r1[:,None]/Pq)**2*v).sum()
print("free-chain covariance: noise/signal x n (iid, lower bound)",N/S)
