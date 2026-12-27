"""Exact: inflation of the clamped +1 phase, mediator s-a-t against direct s-t edge, and noise-to-signal of (on-off)."""
import numpy as np, itertools
sig=lambda x:1/(1+np.exp(-2*x)); S=np.array(list(itertools.product([-1,1],repeat=2)),float)
def direct(h,g,J):
    lam=(sig(g+J)-sig(g-J))*(sig(h+J)-sig(h-J)); return (1+lam)/(1-lam)
def direct_mat(h,g,J):   # independent check: full transfer matrix on s
    A=np.array([[1-sig(g+J*s),sig(g+J*s)] for s in(-1,1)]);B=np.array([[1-sig(h+J*t),sig(h+J*t)] for t in(-1,1)]);P=A@B
    pi=np.array([P[1,0],P[0,1]]);pi/=pi.sum();f=np.array([-1,1.])-pi@[-1,1];x=np.linalg.solve(np.eye(2)-P+pi[None].repeat(2,0),f);v=pi@f**2;return (2*(pi*f)@x-v)/v
def med(h,g,J,n=1):
    a=.5*np.arccosh(np.exp(2*J/n)); A=np.array(list(itertools.product([-1,1],repeat=n)),float)
    Pa=np.prod(sig((a*S.sum(1))[:,None,None]*A[None]),2); fs=np.stack([h+a*A.sum(1),g+a*A.sum(1)],1); T=Pa@np.prod(sig(fs[:,None]*S[None]),2)
    ev,V=np.linalg.eig(T.T);pi=np.real(V[:,np.argmax(ev.real)]);pi/=pi.sum();f=S[:,0]-pi@S[:,0];v=pi@f**2
    return (2*(pi*f)@np.linalg.solve(np.eye(4)-T+pi[None].repeat(4,0),f)-v)/v
r=np.random.default_rng(0)
for sd in(.1,.6,1.1):
    H=r.normal(0,sd,(400,2))
    print('field sd',sd,'cek formula',max(abs(direct(h,g,1.)-direct_mat(h,g,1.)) for h,g in H[:50]))
    for J in(.35,.5,.75,1.,1.25):
        T=np.tanh(J);th,tg=np.tanh(H.T);m=(th+T*tg)/(1+T*th*tg);sg=np.mean((m-th)**2);vo=1-m*m
        i1=direct(H[:,0],H[:,1],J);im=np.array([med(h,g,J) for h,g in H]);i2=np.array([med(h,g,J,2) for h,g in H[:100]])
        ew=T*T*(1-th**2)**2*(1-tg**2)/(1+T*th*tg)**4   # delta method, reweighted off samples (t part only)
        print(f' J {J}: inflasi mediator {im.mean():.2f} 2-mediator {i2.mean():.2f} direct {i1.mean():.2f} | noise var x1 sampel / isyarat^2: mediator {np.mean(vo*im)/sg:.0f} direct {np.mean(vo*i1)/sg:.0f} direct x2 replika {np.mean(vo*i1)/2/sg:.0f}')
