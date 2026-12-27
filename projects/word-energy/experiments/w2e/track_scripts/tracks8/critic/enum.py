import sys,itertools,numpy as np
sys.path.insert(0,'experiments/w2e/sgns_scale_v1')
import rw, jax, jax.numpy as jnp
print('Q',rw.Q,'fields a/b',rw.Q['a0'],rw.Q['ay'],'degree/size')
rng=np.random.default_rng(0)
def lse(x): m=x.max(); return m+np.log(np.exp(x-m).sum())
S3=np.array(list(itertools.product([-1,1],repeat=3)))
# (A) gadget: marginal over a,b,c, exact and printed coefficients
for tag,al,e,a0,ay in (('code',rw.Q['al'],rw.Q['e'],rw.Q['a0'],rw.Q['ay']),('printed',1.2,.794,1.455,-.705)):
  for y in (1,-1):
    L={ (s,t): lse(np.array([al*(a+b)*(s+t)+e*c*(s-t)+(a-b)*(a0+ay*y) for a,b,c in S3])) for s in(1,-1) for t in(1,-1)}
    print(tag,'y',y,'J=',(L[1,1]+L[-1,-1]-L[1,-1]-L[-1,1])/4,'fields',(L[1,1]+L[1,-1]-L[-1,1]-L[-1,-1])/4,(L[1,1]-L[1,-1]+L[-1,1]-L[-1,-1])/4)
# (B) Eq 1 as printed, M hubs x c dims, brute force over y; s,t summed by enumeration per dimension
def enum(h,g,M,K,f,corr=0.,J=1.):
  c=h.size//M; ys=list(itertools.product([-1,1],repeat=M)); lw=[]; mom=[]
  for y in ys:
    v=f/2*sum(y)+K*sum(y[b]*y[b+1] for b in range(M-1))+corr*sum(y)
    ms=[]
    for d in range(h.size):
      st=[(s,t) for s in(1,-1) for t in(1,-1)]; q=np.array([h[d]*s+g[d]*t+J*(1+y[d//c])/2*s*t for s,t in st]); z=lse(q); v+=z; ms.append(sum(np.exp(q-z)*[s for s,_ in st]))
    lw.append(v); mom.append(ms)
  lw=np.array(lw); return np.array(ys),lw,lw-lse(lw),np.array(mom)
rw_u=lambda h,g,f:np.array([f+np.log(1+np.tanh(1)*np.tanh(h[i:i+3])*np.tanh(g[i:i+3])).sum() for i in range(0,h.size,3)])
for M,K in ((1,0.),(2,1.25)):
  h=rng.normal(0,1,3*M); g=rng.normal(0,1,3*M); f=rw.field_f(M,K)
  P2=np.asarray(rw.marginals(jnp.asarray(rw_u(h,g,f))[None],K))[0]
  for tag,corr in (('Eq1 as printed',0.),('Eq1 with -(3/2)log cosh J per hub',-1.5*np.log(np.cosh(1)))):
    ys,_,lp,_=enum(h,g,M,K,f,corr); print('M',M,tag,'P(y)',[np.exp(lp)[ys[:,b]==1].sum() for b in range(M)],'Eq2:',P2)
  # null evidence mean
  z=np.zeros(3*M)
  for corr in (0.,-1.5*np.log(np.cosh(1))): ys,_,lp,_=enum(z,z,M,K,f,corr); print('  null mean P',np.mean([np.exp(lp)[ys[:,b]==1].sum() for b in range(M)]))
  corr=-1.5*np.log(np.cosh(1))
  for l in (0,1):
    def loss(h):
      ys,_,lp,_=enum(h,g,M,K,f,corr); return -lp[(ys==2*l-1).all(1)][0]
    fd=np.array([(loss(h+1e-5*np.eye(3*M)[d])-loss(h-1e-5*np.eye(3*M)[d]))/2e-5 for d in range(3*M)])
    ys,_,lp,m=enum(h,g,M,K,f,corr); P=[np.exp(lp)[ys[:,b]==1].sum() for b in range(M)]
    on=m[(ys==1).all(1)][0]; off=m[(ys==-1).all(1)][0]; eq=np.array([(P[d//3]-l)*(on[d]-off[d]) for d in range(3*M)])
    code=np.asarray(rw.own_grad(K,3)(None,jnp.asarray(h)[None],jnp.asarray(g)[None],jnp.array([float(l)]))[0])[0]
    print('  l',l,'|eq4-FD|',abs(eq-fd).max(),'|code-FD|',abs(code-fd).max())
    pool=(np.mean(P)-l)*(on-off); print('   pooled rule vs true gradient, max diff',abs(pool-fd).max())
