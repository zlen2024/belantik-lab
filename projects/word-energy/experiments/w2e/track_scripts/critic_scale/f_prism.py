# independent enumeration (2^16 states, D=8, 2 blocks) of the prism score and gradient identity
import numpy as np,itertools
r=np.random.default_rng(5);J=.5;X=np.array(list(itertools.product((-1.,1.),repeat=8)));s,t=X[:,:4],X[:,4:]
fe=np.concatenate([s,t,s*np.roll(s,-1,1),t*np.roll(t,-1,1)],1);x=(s*t).sum(1)
th=r.normal(0,.7,(2,16));lz=lambda e:np.logaddexp.reduce(e)
sc=lambda th:sum(lz(fe@a+J*x)-lz(fe@a)-4*np.log(np.cosh(J)) for a in th)-np.log(5)
F=lambda th,l:np.logaddexp(0,-(2*l-1)*sc(th))
# full joint: y with field from the two blocks, log(1/5) prior and normaliser
e0=[fe@a for a in th];Zp=np.logaddexp.outer(e0[0]+J*x,np.full(1,-1e9));lp=lz(np.add.outer(e0[0]+J*x,e0[1]+J*x).ravel())-8*np.log(np.cosh(J))-np.log(5);lm=lz(np.add.outer(*e0).ravel())
print('score vs joint log-odds',abs(sc(th)-(lp-lm)))
for l in(0,1):
    g=[]
    for a in th:
        on=np.exp(fe@a+J*x);off=np.exp(fe@a);g.append((1/(1+np.exp(-sc(th)))-l)*(on@fe/on.sum()-off@fe/off.sum()))
    fd=np.zeros((2,16))
    for i in np.ndindex(2,16):
        d=np.zeros((2,16));d[i]=1e-5;fd[i]=(F(th+d,l)-F(th-d,l))/2e-5
    print('label',l,'max grad err',abs(np.array(g)-fd).max())
# rim alone: what does a rim change when J is weak? score with and without rims, same fields
e=np.load('emb_prism_.5_8.npz')['emb'];print('trained rim rms',np.sqrt((e[...,8:]**2).mean()),'field rms',np.sqrt((e[...,:8]**2).mean()))
