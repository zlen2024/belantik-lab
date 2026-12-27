import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
E=table(0); Ej=jnp.asarray(E); opt=dict(occ=jnp.asarray(occ),mu0=jnp.asarray(E[ok].mean(0)))
def T(n,f,*a):
    t=time.time(); jax.block_until_ready(f(*a)); c=time.time()-t; t=time.time(); [jax.block_until_ready(f(*a)) for _ in range(5)]; print(n,"compile",round(c,2),"run",round((time.time()-t)/5,4),flush=True)
key=jax.random.PRNGKey(0); dr=jax.jit(lambda k:draw(k,Ej,64,opt)); T("draw",dr,key); g,a,b,c,_=dr(key); h=jnp.asarray(np.random.default_rng(0).normal(0,.5,(NP,48)),jnp.float32)
def L(h): x=D_lad(h[:,None],3*g,[a,b,c],1.25); return jax.nn.softplus(x[1]-x[0]).sum()+jax.nn.softplus(x[2]-x[0]).sum()
T("fwd",jax.jit(L),h); T("grad",jax.jit(jax.value_and_grad(L)),h)
def L2(h): x=[S_lad(h[:,None],3*g,q,1.25) for q in (a,b,c)]; return jax.nn.softplus(x[1]-x[0]).sum()+jax.nn.softplus(x[2]-x[0]).sum()
print("grad error v autodiff of rw.logZ",float(abs(jax.grad(L)(h)-jax.grad(L2)(h)).max()/abs(jax.grad(L2)(h)).max()))
