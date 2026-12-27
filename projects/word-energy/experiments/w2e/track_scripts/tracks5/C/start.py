"""does a neutral start (hubs, relays: fair coin) shorten warm-up? same program and stationary law. start.py SCALE"""
from common import *
sc = float(sys.argv[1]); N,Rp,TT,G = 256,4,16,32; f = np.load(O/"F96.npy")*sc; w,x,y,m = T(CF).draw(9,0); j = np.flatnonzero(m[0])[::max(1,m[0].sum()//N)][:N]; h,g = f[w[0][j]],f[x[0][j]]; hh,gg = [jnp.asarray(np.tile(v,(Rp,1))) for v in (h,g)]; K = 1.25; q = np.asarray(exact_err(jnp.asarray(h),jnp.asarray(g),0,K)[0]).sum(1); D = 96
def mk(neutral):
    def go(k):
        kk,prog,st,keep,inv,n = pool.program(k,32,K,hh,gg)
        if neutral: st = [jax.random.bernoulli(jax.random.fold_in(k,50+i), .5, s.shape) if i in keep or s.shape[0]==31 else s for i,s in enumerate(st)]
        b = F.sample_with_observation(kk,prog,F.SamplingSchedule(G,TT,G),st,[],None,pool.Trace(keep))[1]; return b.sum(1).reshape(TT,Rp,N).mean(1)
    return jax.jit(go)
print("block sizes", [s.shape[0] for s in pool.program(jax.random.key(0),32,K,hh,gg)[2]])
with eng.patched(True,True):
    for ne in (0,1):
        fn = mk(ne); A = 0; n = 0; t0 = time.time()
        while time.time()-t0 < 60: A = A+np.asarray(fn(jax.random.key(9000+n)),np.float64); n += 1
        s = A/n; print("neutral" if ne else "today  ", "reps", n*Rp, " ".join(f"{32*(t+1)}: {(s[t]-q).mean()/32:+.4f}/{np.polyfit(q,s[t],1)[0]:.3f}" for t in (0,1,3,5,7,9,11,13,15)), flush=True)
