# exact y-chain: y -> (s,t)|y exact -> y. Lower bound on tau of any single-y design (hub or consensus with perfect copies).
import numpy as np
rng=np.random.default_rng(0); sg=lambda x:1/(1+np.exp(-x)); L5=np.log(5)
def tau(D,J,n=20000,pairs=60,off=-L5):
    T=np.tanh(J);out=[]
    for _ in range(pairs):
        rho=rng.uniform(-.3,.5);h=rng.normal(0,.7,D);g=rho*h+rng.normal(0,.6,D);u,v=np.tanh(h),np.tanh(g)
        p0=(1+u*v)/2                                  # P(s t=+1 | y=-)
        p1=p0*np.exp(J)/(p0*np.exp(J)+(1-p0)*np.exp(-J))
        lo=lambda p:J*(2*(rng.random((n,D))<p)-1).sum(1)-D*np.log(np.cosh(J))+off
        a=sg(-lo(p1)).mean();b=sg(lo(p0)).mean();lam=1-a-b;out.append((1+lam)/(1-lam))
    return np.median(out),np.percentile(out,90)
for D in (8,16,32,64,128,256):
    print(D,'J=.5 tau med/p90 %.1f %.1f'%tau(D,.5),'| J=.5*sqrt(8/D) %.1f %.1f'%tau(D,.5*np.sqrt(8/D)),flush=True)
