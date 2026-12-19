"""Joint Ising affinity modulo relabelling each independent latent selector."""
from __future__ import annotations
import itertools
import numpy as np
from scipy.special import logsumexp
from word_energy.w2e import plan_a


def similarities(rows, anchors):
    """Return raw joint and per-module selector-aligned joint scores."""
    spins=128
    h,j,a=plan_a.unpack(rows,spins)
    states=np.asarray(list(itertools.product((-1.,1.),repeat=7)),dtype=rows.dtype)
    leaves,selector=states[:,:6],states[:,-1]
    flip=np.arange(len(states))^1
    raw=np.zeros((len(anchors),len(rows)),dtype=np.float64)
    aligned=np.zeros_like(raw)
    for block in range(21):
        logw=h[:,block]@leaves.T+(j[:,block]@leaves.T)*selector+a[:,block,None]*selector
        probs=np.exp(.5*(logw-logsumexp(logw,axis=-1,keepdims=True)))
        anchor=probs[anchors]
        same=anchor@probs.T
        other=anchor[:,flip]@probs.T
        raw+=np.log(np.maximum(same,1e-30))
        aligned+=np.log(np.maximum(np.maximum(same,other),1e-30))
    x=rows[:,126:128].astype(np.float64)
    y=x[anchors,None,:]
    free=(np.logaddexp((x+y)/2,-(x+y)/2)-.5*np.logaddexp(x,-x)-.5*np.logaddexp(y,-y)).sum(axis=-1)
    return raw+free,aligned+free


def relabel(rows,signs):
    """Apply independent hidden coordinate flips without changing visible spins."""
    flipped=np.array(rows,copy=True)
    flipped[:,128:254]=(flipped[:,128:254].reshape(-1,21,6)*signs[...,None]).reshape(-1,126)
    flipped[:,254:]*=signs
    return flipped
