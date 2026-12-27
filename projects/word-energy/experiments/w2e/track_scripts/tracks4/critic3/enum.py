# one 5-spin group (s,t,a,b,c) by brute force; own code; compared with readout.exact's closed form
import itertools, numpy as np
A=B0=.9; EC=.5*np.arccosh(np.cosh(2*A+B0)*np.cosh(2*A-B0)/np.cosh(B0)**2); print("EC",EC)
def en(h,g,on=1.,ec=EC):
    Z=0;m=0;st=0;S=np.zeros(4)
    for s,t,a,b,c in itertools.product((-1,1),repeat=5):
        w=np.exp(h*s+g*t+B0*a-B0*b+on*(A*(s*a+t*a+s*b+t*b)+ec*(s*c-t*c)));Z+=w;m+=w*((b==1)*1.-(a==1)*1.);S[(s+1)+(t+1)//2]+=w
    return m/Z,S/Z
r=np.random.default_rng(0); H=r.normal(0,1,(200,2)); v=np.array([en(*x)[0] for x in H]); X=np.c_[np.ones(200),np.tanh(H[:,0])*np.tanh(H[:,1])]; c,res,_,_=np.linalg.lstsq(X,v,rcond=None); print("coef",c,"max err",abs(X@c-v).max())
h,g=.7,-.4; print("example",h,g,en(h,g)[0],"off",en(h,g,0)[0],en(-h,g,0)[0])
P=en(h,g)[1]; q=lambda x:1/(1+np.exp(-2*x)); print("P(s,t)",P.round(6),"indep",[round((q(h) if s>0 else 1-q(h))*(q(g) if t>0 else 1-q(g)),6) for s in(-1,1) for t in(-1,1)])
f=lambda k:(np.tanh(A*k-B0)-np.tanh(A*k+B0))/2; print("cond read agree",f(2),f(-2),"disagree",f(0),"diff/2",(f(2)-f(0))/2)
