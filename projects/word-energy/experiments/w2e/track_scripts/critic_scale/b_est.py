# coefficient sigma(score) from n off + n on block samples per spin; one-sided EXP, two-sided BAR, delta-corrected, and host-y Gibbs
import numpy as np, itertools
rng=np.random.default_rng(1); sg=lambda x:1/(1+np.exp(-np.clip(x,-50,50))); L5=np.log(5)
def bar(w0,w1):            # w = J*sum st - c log cosh J ; w0 from off, w1 from on ; solve sum sg(w0-F... ) ; vectorised bisection
    lo=np.full(w0.shape[1:],-6.);hi=-lo
    for _ in range(30):
        m=(lo+hi)/2; f=sg(w0-m).sum(0)-sg(m-w1).sum(0)   # decreasing in m
        lo=np.where(f>0,m,lo);hi=np.where(f>0,hi,m)
    return (lo+hi)/2
def run(D,J,n=32,c=1,pairs=20,reps=200):
    e={k:[] for k in('exp','exp+corr','bar','bar+corr')};S0=[];rng2=rng
    X=np.array(list(itertools.product((-1.,1.),repeat=2*c)));xx=(X[:,:c]*X[:,c:]).sum(1)
    for _ in range(pairs):
        rho=rng.uniform(-.3,.5);h=rng.normal(0,.7,D);g=rho*h+rng.normal(0,.6,D);B=D//c
        k=rng.normal(0,.4,(B,c));m=rng.normal(0,.4,(B,c));F=np.concatenate([h.reshape(B,c),g.reshape(B,c)],1)@X.T
        if c>1:F=F+k@(X[:,:c]*np.roll(X[:,:c],-1,1)).T+m@(X[:,c:]*np.roll(X[:,c:],-1,1)).T
        w=J*xx-c*np.log(np.cosh(J));p0=np.exp(F-F.max(1,keepdims=True));p0/=p0.sum(1,keepdims=True)
        R=(p0*np.exp(w)).sum(1);p1=p0*np.exp(w)/R[:,None];S=np.log(R).sum()-L5
        val=np.unique(w);P0=np.stack([p0[:,w==v].sum(1) for v in val],1);P1=np.stack([p1[:,w==v].sum(1) for v in val],1)
        smp=lambda P:val[np.minimum((rng.random((n,reps,B,1))>P.cumsum(1)[None,None]).sum(-1),len(val)-1)]
        w0,w1=smp(P0),smp(P1);r=np.exp(w0);m0=r.mean(0);vr=r.var(0,ddof=1)/n/m0**2
        ex=np.log(m0);sE=ex.sum(1)-L5;b=bar(w0,w1);sB=b.sum(1)-L5
        f=sg(w0-b);vb=f.var(0,ddof=1)/n/f.mean(0)**2;f=sg(b-w1);vb=vb+f.var(0,ddof=1)/n/f.mean(0)**2
        V=vr.sum(1);VB=vb.sum(1);d2=lambda s:(lambda q:q*(1-q)*(1-2*q))(sg(s))
        tr=sg(S)
        e['exp'].append((sg(sE)-tr).tolist());s=sE+V/2;e['exp+corr'].append((sg(s)-V/2*d2(s)-tr).tolist())
        e['bar'].append((sg(sB)-tr).tolist());e['bar+corr'].append((sg(sB)-VB/2*d2(sB)-tr).tolist());S0.append((sB-S).std())
    return ' '.join(f"{k}: |bias| {np.abs(np.mean(v,1)).mean():.4f} rms {np.sqrt(np.mean(np.square(v))):.3f};" for k,v in e.items())+f" sd(score,bar) {np.mean(S0):.2f}"
for c in (4,):
  for D in (8,64):
    print('c',c,'D',D,'J=.5',run(D,.5,c=c,reps=60),flush=True)
    if D>8:print('c',c,'D',D,'J scaled',run(D,.5*np.sqrt(8/D),c=c,reps=60),flush=True)
