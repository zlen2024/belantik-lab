"""Independent p-bit embedding, fixed field mapping and exact partition readout."""
from pathlib import Path
import hashlib
import json
import numpy as np

C = .25
DIM = 300
SEEDS = (17,29,43)
CORPUS_SHA = '47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d'
TEACHER_SHA = 'f21bb5e73782e07eb4ec804552439fbaf78daf7ee3699623782025c526ced7a3'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def normalize(rows):
    rows=np.asarray(rows,dtype=np.float32)
    norm=np.linalg.norm(rows.astype(np.float64),axis=1,keepdims=True)
    if (norm<=0).any() or not np.isfinite(norm).all():
        raise ValueError('Invalid vector norms')
    return (rows/norm).astype(np.float32)


def encode(rows):
    x=np.asarray(rows,dtype=np.float64)
    if not np.isfinite(x).all() or np.max(np.abs(x))>1.000001:
        raise ValueError('Expected normalized coordinates')
    angle=np.pi/4-C*x
    return np.log(np.cos(angle)/np.sin(angle)).astype(np.float32)


def log_z(h):
    return np.logaddexp(h,-h).sum(axis=-1)


def affinity(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    return log_z((a+b)*.5)-.5*(log_z(a)+log_z(b))


def rank_fields(fields, anchor, top=10, chunk=4096):
    a=fields[anchor].astype(np.float64)
    scores=np.empty(len(fields),dtype=np.float64)
    for start in range(0,len(fields),chunk):
        stop=min(start+chunk,len(fields))
        scores[start:stop]=affinity(a,fields[start:stop])
    scores[anchor]=-np.inf
    return np.lexsort((np.arange(len(fields)),-scores))[:top]


def layout(n=900):
    if n<1 or n>900:
        raise ValueError('Unsupported graph size')
    sites=[(5*(i//30),5*(i%30)) for i in range(n)]
    bases=((1,0),(2,1),(2,3),(4,1))
    offsets={(a,b) for x,y in bases for a,b in ((x,y),(-y,x),(-x,-y),(y,-x))}
    used=set(sites)
    if len(used)!=n or any((x+dx,y+dy) in used for x,y in sites for dx,dy in offsets):
        raise RuntimeError('Unexpected edge in ideal Z1 lattice')
    return {'coordinates':sites,'edges':[], 'max_degree':0,'spin_count':n,
            'span':[max(x for x,y in sites)+1,max(y for x,y in sites)+1],
            'scope':'ideal Z1 offset graph; all other couplings must be isolated, hardware unverified'}


def fixture():
    from itertools import product
    from scipy.special import logsumexp
    rng=np.random.default_rng(29043)
    samples=rng.normal(size=(20,6));samples/=np.linalg.norm(samples,axis=1,keepdims=True)
    h=encode(samples).astype(np.float64)
    states=np.asarray(list(product((-1.,1.),repeat=6)))
    a,b=h[:10],h[10:]
    la=a@states.T;lb=b@states.T
    probs_a=np.exp(la-logsumexp(la,axis=-1,keepdims=True))
    probs_b=np.exp(lb-logsumexp(lb,axis=-1,keepdims=True))
    exact=np.log(np.sqrt(probs_a*probs_b).sum(axis=-1))
    f=affinity(a,b)
    trig=np.log(np.cos(C*(samples[:10]-samples[10:]))).sum(axis=-1)
    assert np.max(abs(f-exact))<1e-12
    assert np.max(abs(f-trig))<1e-7
    assert max(abs(affinity(h,h)))<1e-12
    return {'enumeration_max_abs':float(max(abs(f-exact))),'trig_float32_max_abs':float(max(abs(f-trig))), 'graph':layout()}

