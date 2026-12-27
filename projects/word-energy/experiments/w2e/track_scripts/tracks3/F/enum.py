"""Independent enumeration of the ACTUAL edge list of readout.program (hubs/relays off), D=3: 15 active spins, 32,768 states. exact() of readout.py is not used."""
import sys; sys.path.insert(0,"../spin_read_v1")
import numpy as np, itertools, readout as R
D=3; E,w,col=R.program(D); ids=sorted({i for e in E for i in e}); assert ids==list(range(5*D)),ids
X=np.array(list(itertools.product((-1,1),repeat=5*D)),float); E=np.array(E); q=np.zeros(len(X))
for (a,b),j in zip(E,w): q+=float(j)*X[:,a]*X[:,b]
A=J=.9; S=np.sinh(2*A); P=np.cosh(2*J+A)*np.cosh(2*J-A); Q=np.cosh(A)**2; al=-(S/4)*(1/P+1/Q); be=(S/4)*(1/Q-1/P); print("edges",len(E),"EC",R.EC,"alpha",al,"beta",be)
r=np.random.default_rng(0); m=0; md=0; vs=[]
z=np.tile([A,-A,0.],D)
for sc in (.1,.8,4.):
  for _ in range(4):
    h,g=r.normal(0,sc,(2,D)); u=q+X@np.r_[h,g,z]; p=np.exp(u-u.max()); p/=p.sum()
    up=(X+1)/2; a=up[:,[2*D+3*k for k in range(D)]].sum(1); b=up[:,[2*D+3*k+1 for k in range(D)]].sum(1); v=p@(b-a); e=D*al+be*(np.tanh(h)*np.tanh(g)).sum(); m=max(m,abs(v-e)); md=max(md,np.abs(p@(X[:,:D]*X[:,D:2*D])-np.tanh(h)*np.tanh(g)).max()); vs.append(p@(b-a)**2-v*v)
print("max |enumeration - identity|",m,"max |E[st]-tanh tanh|",md,"var per independent sweep, D=3:",min(vs),max(vs))
# THRML MC against identity, D=48, trained table replaced by random fields
import jax; U,W=r.normal(0,.6,(2,512,48)).astype(np.float32); i=np.arange(4096)%512; j=(np.arange(4096)*7+i//3)%512
s=R.sampled(jax.random.key(1),U,W,i,j,1024,B=4096)/1024.; e=48*al+be*(np.tanh(U[i])*np.tanh(W[j])).sum(1); d=s-e; print("THRML 4096 pairs x1024: mean diff",d.mean(),"+-",d.std()/64,"sd",d.std(),"slope",np.polyfit(e,s,1)[0], "iid sd would be ~",np.sqrt(np.mean(vs)*16/1024))
