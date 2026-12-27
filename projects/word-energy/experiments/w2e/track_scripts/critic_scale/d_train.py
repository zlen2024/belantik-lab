# DEV-only exact-gradient training, 600k positives. python d_train.py arm D lr [seeds]
import sys;sys.path.insert(0,sys.argv[1]);import numpy as np,jax,jax.numpy as jnp,time
from data import OUT,V
arm,D,lr,seeds=sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]);B,K=256,5;N=600_000;L5=float(np.log(5))
z=np.load(OUT);FIT=jnp.asarray(z['fit_pairs']);CDF=jnp.asarray(np.cumsum(z['noise']),jnp.float32);LAB=jnp.tile(jnp.arange(K+1)==0,B)
name,*a=arm.split(':');a=[float(x) for x in a]
c=4;M=D//c;P=2*D if name=='prism' else D
lt=lambda h,g,J:jnp.log1p(jnp.tanh(J)*jnp.tanh(h)*jnp.tanh(g))
S2=jnp.array([[1,1],[1,-1],[-1,1],[-1,-1]],jnp.float32)
def ringZ(L,Kr):          # log Z of ring, per-copy log-odds L (...,M), bond exp(K y y')/exp(K)
    W=jnp.array([[1.,np.exp(-2*Kr)],[np.exp(-2*Kr),1.]]);X=jnp.broadcast_to(jnp.eye(2),L.shape[:-1]+(2,2));ls=0.
    for m in range(L.shape[-1]):
        l=L[...,m];X=jnp.einsum('...ij,jk->...ik',X*jnp.stack([jnp.exp(l-jax.nn.softplus(l)),jnp.exp(-jax.nn.softplus(l))],-1)[...,None,:],W);ls=ls+jax.nn.softplus(l)
        n=X.sum((-1,-2),keepdims=True);X=X/n;ls=ls+jnp.log(n[...,0,0])
    return ls+jnp.log(jnp.trace(X,axis1=-2,axis2=-1))
def prismZ(h,g,k,m,J):    # blocks (...,b,4): log Z of the c=4 prism by 4x4 transfer matrices
    X=None;ls=0.
    for i in range(4):
        F=h[...,i,None]*S2[:,0]+g[...,i,None]*S2[:,1]+J*S2[:,0]*S2[:,1]
        T=F[...,:,None]+k[...,i,None,None]*jnp.outer(S2[:,0],S2[:,0])+m[...,i,None,None]*jnp.outer(S2[:,1],S2[:,1])
        mx=T.max((-1,-2),keepdims=True);T=jnp.exp(T-mx);ls=ls+mx[...,0,0];X=T if X is None else sum(X[...,:,j,None]*T[...,None,j,:] for j in range(4))
        n=X.sum((-1,-2),keepdims=True);X=X/n;ls=ls+jnp.log(n[...,0,0])
    return ls+jnp.log(jnp.trace(X,axis1=-2,axis2=-1))
def score(p,q):
    if name=='w2v':return (p*q).sum(-1)
    if name=='match':return lt(p,q,a[0]).sum(-1)
    if name=='ring':return lt(p,q,a[0]).sum(-1)
    if name=='prism':
        r=lambda x:x.reshape(x.shape[:-1]+(M,4));h,k,g,m=r(p[...,:D]),r(p[...,D:]),r(q[...,:D]),r(q[...,D:])
        return (prismZ(h,g,k,m,a[0])-prismZ(h,g,k,m,0.)-4*float(np.log(np.cosh(a[0])))).sum(-1)
if name=='ring':
    lo,hi=-8.,0.
    for _ in range(40):
        f=(lo+hi)/2;e=1e-2;d=(ringZ(jnp.full((M,),f+e),a[1])-ringZ(jnp.full((M,),f-e),a[1]))/(2*e)/M
        lo,hi=(f,hi) if d<1/6 else (lo,f)
    def loss(p,q):
        L=lt(p,q,a[0]).reshape(p.shape[0],M,c).sum(-1)+f;return (ringZ(L,a[1])-jnp.where(LAB,L.sum(-1),0.)).sum()
else:
    def loss(p,q):return jax.nn.softplus(-jnp.where(LAB,1.,-1.)*(score(p,q)-L5)).sum()
G=jax.grad(loss,(0,1));steps=N//B
def step(p,i,seed):
    k1,k2=jax.random.split(jax.random.fold_in(jax.random.key(seed),i));x=FIT[jax.random.randint(k1,(B,),0,len(FIT))]
    n=jnp.minimum(jnp.searchsorted(CDF,jax.random.uniform(k2,(B,K))),V-1);w=jnp.repeat(x[:,0],K+1);cc=jnp.concatenate([x[:,1:],n],1).ravel()
    dh,dg=G(p[0][w],p[1][cc]);e=lr*(1-i/steps);return (p[0].at[w].add(-e*dh),p[1].at[cc].add(-e*dg)),None
fitf=jax.jit(lambda p,s:jax.lax.scan(lambda p,i:step(p,i,s),p,jnp.arange(steps))[0]);sc=jax.jit(score);gains=[]
pp,neg=z['dev_pairs'],z['dev_neg']
for s in range(seeds):
    p0=np.random.default_rng([s,1]).normal(0,.1,(2,V,P))
    if name=='prism' and len(a)>1:p0[...,D:]*=a[1]
    t=time.time();p=fitf(tuple(jnp.asarray(p0,jnp.float32)),s);w=0.
    # score matrix over the 1,000 x 1,000 vocabulary: smaller than scoring 2M pairs
    if s==0:np.savez('emb_'+arm.replace(':','_')+f'_{D}.npz',emb=np.stack([np.asarray(x) for x in p]))
    SM=np.concatenate([np.asarray(sc(jnp.repeat(p[0][i:i+50],V,0),jnp.tile(p[1],(50,1)))).reshape(50,V) for i in range(0,V,50)])
    sp=SM[pp[:,0],pp[:,1]][:,None];sn=SM[pp[:,:1],neg];gains.append(float(((sp>sn)+.5*(sp==sn)).mean()-.5) if np.isfinite(SM).all() else None)
print(arm,'D',D,'par',P,'lr',lr,'gain',None if None in gains else round(np.mean(gains),4),[g and round(g,4) for g in gains],f'{time.time()-t:.0f}s/seed',('f=%.3f'%f if name=='ring' else ''),flush=True)
