"""trace.py SCALE K SEED SECONDS NAME: hub reads every 32 sweeps up to 1408, N pairs x many replicas; stores mean hub bits per pair and second moments of the hub sum."""
from common import *
sc, K, seed, sec, name = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; N, Rp, TT, G = 256, 4, 44, 32
f = np.load(O/"F96.npy")*sc if sc else np.random.default_rng([0,1]).normal(0,.1,(5000,96)).astype(np.float32)
w,x,y,m = T(CF).draw(9,0); j = np.flatnonzero(m[0])[::max(1,m[0].sum()//N)][:N]; h,g,y = f[w[0][j]],f[x[0][j]],y[0][j]     # half teacher neighbours, half random
hh,gg = jnp.asarray(np.tile(h,(Rp,1))),jnp.asarray(np.tile(g,(Rp,1))); Q = np.asarray(exact_err(jnp.asarray(h),jnp.asarray(g),0,K)[0])
@jax.jit
def go(k):
    b = pool.hub_trace(k,hh,gg,K,TT,G,G).reshape(TT,32,Rp,N); s = b.sum(1).astype(jnp.float32)-8*0
    return b.sum(2), jnp.einsum("trn,urn->ntu",s,s)
A = 0; B = 0.; n = 0; keys = jax.random.split(jax.random.key(100+seed), 5000)
with eng.patched(True,True):
    t0 = time.time(); q = 0
    while time.time()-t0 < sec:
        a,b = go(keys[q]); A = A+np.asarray(a,np.int64); B = B+np.asarray(b,np.float64); n += Rp; q += 1
        if q == 1: t1 = time.time()
print(name,"reps",n,"compile+1",round(t1-t0,1),"s/call",(time.time()-t1)/max(q-1,1), flush=True)
np.savez_compressed(O/f"tr_{name}.npz", A=A/n, B=(B/n).astype(np.float32), n=n, P=Q, y=y)
