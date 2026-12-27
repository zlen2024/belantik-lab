"""READY CONFIG, only smoke-tested. Full THRML-only training with fast.grad; same data order, init, lr schedule as train.py.
python train_b.py --D 8 --lr .28 --seed 0 --positives 1200000 --on 128 32 --off 256 --free 64 --out <file.npz> [--stop N steps for a timing smoke test]"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np, jax, jax.numpy as jnp, fast, rw, train as TR
q=argparse.ArgumentParser(); a=q.add_argument
a("--D",type=int,default=8);a("--lr",type=float,default=.28);a("--seed",type=int,default=0);a("--positives",type=int,default=600_000);a("--on",type=int,nargs=2,default=[256,64]);a("--off",type=int,default=256);a("--free",type=int,default=128);a("--K",type=float,default=.5);a("--J",type=float,default=1.);a("--out");a("--stop",type=int,default=0); o=q.parse_args()
assert o.stop or (o.out and not Path(o.out).exists()); KN,BT,V=5,256,1000; steps=o.positives//BT
z=np.load(TR.HERE.parent/"sgns_spin_v1/runs/data.npz"); fit=z["fit_pairs"]; r=np.random.default_rng([o.seed,2])   # same FIT pairs; old DEV file on purpose
pos=fit[r.integers(0,len(fit),(steps,BT))]; neg=r.choice(V,(steps,BT,KN),p=z["noise"])
w=np.repeat(pos[...,:1],6,2).reshape(steps,-1).astype(np.int32); x=np.concatenate([pos[...,1:],neg],2).reshape(steps,-1).astype(np.int32); lab=jnp.tile(jnp.arange(6)==0,BT).astype(jnp.float32)
rw.J=o.J; rw.field_f(o.D//4,o.K); G=fast.grad(o.K,4,3,tuple(o.on),o.off,o.free); lrs=o.lr*(1-np.arange(steps)/steps).clip(1e-3)
@jax.jit
def chunk(p,xs):
    def f(p,a): w,x,lr,k=a; dh,dg=G(k,p,w,x,lab); return p.at[0,w].add(-lr*dh).at[1,x].add(-lr*dg),None
    return jax.lax.scan(f,p,xs)[0]
p=jnp.asarray(TR.init(o.seed,o.D)); keys=jax.random.split(jax.random.key(1000+o.seed),steps); n=o.stop or max(steps//20,1); t=time.time()
for i in range(0,o.stop*3 or steps,n):
    s=slice(i,min(i+n,steps)); p=jax.block_until_ready(chunk(p,(w[s],x[s],jnp.asarray(lrs[s],jnp.float32),keys[s]))); print(s.stop,steps,f"{time.time()-t:.1f}s rms {float((p**2).mean()**.5):.4f}",flush=True)
if o.out: np.savez(o.out,emb=np.asarray(p))
