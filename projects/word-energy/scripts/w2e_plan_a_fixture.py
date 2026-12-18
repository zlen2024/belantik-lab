"""Exact enumeration, gradients, tie/untie scatter and v1 parity for Plan A."""
import itertools
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import plan_a as A, scale_selector as V1
from word_energy.w2e.scale_independent import pair_score

jax.config.update("jax_enable_x64",True)
rng=np.random.default_rng(2017)
states=np.array(list(itertools.product((-1.,1.),repeat=7)))
leaves=states[:,:6]; selector=states[:,-1]
features=np.column_stack([leaves,leaves*selector[:,None],selector])

def brute(a,b,lam):
    spins=len(lam); blocks,visible,params=A.layout(spins)
    h,j,z=A.unpack(a,spins); g,k,y=A.unpack(b,spins)
    ga=np.zeros(params);gb=np.zeros(params);total=0.
    for i in range(blocks):
        ai=np.r_[h[i],j[i],z[i]];bi=np.r_[g[i],k[i],y[i]]
        x,yw=features@ai,features@bi
        cross=(leaves*lam[i*6:(i+1)*6])@leaves.T
        joined=x[:,None]+yw[None,:]+cross
        log_pair=logsumexp(joined)
        p=np.exp(joined-log_pair)
        da=p.sum(axis=1)@features-np.exp(x-logsumexp(x))@features
        db=p.sum(axis=0)@features-np.exp(yw-logsumexp(yw))@features
        ix=np.r_[np.arange(i*6,(i+1)*6),spins+np.arange(i*6,(i+1)*6),spins+visible+i]
        ga[ix]=da;gb[ix]=db
        total+=log_pair-logsumexp(x)-logsumexp(yw)-np.log(np.cosh(lam[i*6:(i+1)*6])).sum()
    s=np.array([-1.,1.])
    for i in range(visible,spins):
        x=a[i]*s; y=b[i]*s
        joint=x[:,None]+y[None,:]+lam[i]*s[:,None]*s[None,:]
        z=logsumexp(joint);p=np.exp(joint-z)
        total+=z-logsumexp(x)-logsumexp(y)-np.log(np.cosh(lam[i]))
        ga[i]=p.sum(axis=1)@s-np.tanh(a[i]);gb[i]=p.sum(axis=0)@s-np.tanh(b[i])
    return total,ga,gb

def check(spins):
    _,visible,p=A.layout(spins); lam=A.couplings(spins).astype(np.float64)
    a,b=rng.normal(0,.3,(2,p))
    expected,ga,gb=brute(a,b,lam)
    got,(d_a,d_b)=jax.value_and_grad(A.score,argnums=(0,1))(a,b,lam)
    error=max(abs(float(got)-expected),float(np.max(np.abs(d_a-ga))),float(np.max(np.abs(d_b-gb))))
    assert error<1e-10,error
    zero_a=a.copy();zero_b=b.copy();zero_a[spins:spins+visible]=0;zero_b[spins:spins+visible]=0
    zero_error=abs(float(A.score(zero_a,zero_b,lam)-pair_score(zero_a[:spins],zero_b[:spins],lam)))
    assert zero_error<1e-10
    old_error=None
    if spins==128:
        old_error=abs(float(A.score(a,b,lam)-V1.score(a,b,lam)))
        np.testing.assert_allclose(A.similarity(np.stack([a,b]),[0,1],spins),V1.similarity(np.stack([a,b]),[0,1]),atol=1e-10)
        assert old_error<1e-10
    return {"spins":spins,"exact_score_gradient_error":error,"zero_coupling_error":zero_error,"v1_error":old_error}

def scatter_check(untied,spins):
    _,_,p=A.layout(spins)
    q=jnp.asarray(rng.normal(0,.2,(8,p)));k=q.copy() if untied else jnp.zeros((1,))
    w=jnp.array([1,1,2]);v=jnp.array([[2,1,2,3,4,2],[2,2,1,3,2,4],[1,1,2,4,5,6]])
    bias=jnp.array(-1.4);rate=jnp.array(.02)
    lam=jnp.asarray(A.couplings(spins))
    def objective(q,k,bias):
        logits=A.score(q[w,None,:], (k if untied else q)[v], lam)+bias
        return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
    loss,(gq,gk,gb)=jax.value_and_grad(objective,argnums=(0,1,2))(q,k,bias)
    exp_q=q-rate*gq;exp_k=k-rate*gk;exp_bias=bias-rate*gb/len(w)
    qnew,knew,bnew,l=A.make_step(spins,untied)(q.copy(),k.copy(),bias,w,v,rate)
    err=max(float(jnp.max(jnp.abs(qnew-exp_q))),float(jnp.max(jnp.abs(knew-exp_k))),abs(float(bnew-exp_bias)),abs(float(l-loss)))
    assert err<1e-10,err
    return {"untied":untied,"spins":spins,"scatter_error":err}

if __name__=="__main__":
    result={"exact":[check(128),check(256)],"scatter":[scatter_check(False,128),scatter_check(True,128),scatter_check(False,256)]}
    print(json.dumps(result,indent=2))
