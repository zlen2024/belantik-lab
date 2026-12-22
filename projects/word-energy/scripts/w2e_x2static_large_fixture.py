"""Synthetic-only check of prospective FIT SVD → unary-Ising conversion."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E
def fixture():
    rng=np.random.default_rng(240900);x=E.normalize(rng.normal(size=(1300,1024)))
    # FIT subset only, held rows play the role of unseen words.
    fit=x[:1100];_,_,vt=np.linalg.svd(fit,full_matrices=False);basis=vt[:900].T
    proj=x@basis;norm=np.linalg.norm(proj,axis=1);z=proj/norm[:,None];h=.5*z
    a=x[1100:1124];old=a@x.T;new=z[1100:1124]@z.T;s=E.affinity(h[1100:1124,None,:],h[None,:,:])
    q=-((h[1100:1124,None,:]-h[None,:,:])**2).sum(-1)/8;r=float(abs(h).max())
    assert np.allclose(q,.5**2/4*(new-1),atol=2e-7)
    assert np.all(s>=q-2e-7) and np.all(s<=q/np.cosh(r)**2+2e-7)
    # |discarded dot| ≤ sqrt(discarded norms squared product).
    product=norm[1100:1124,None]*norm[None,:];lost=np.maximum(1.-norm**2,0)
    bound=abs(1-product)+np.sqrt(lost[1100:1124,None]*lost[None,:])
    assert np.max(abs(new-old)-bound)<1e-6
    for i in range(len(a)):old[i,1100+i]=new[i,1100+i]=s[i,1100+i]=-np.inf
    def overlap(y,z):return float(np.mean([len(set(np.argsort(-p)[:10])&set(np.argsort(-q)[:10]))/10 for p,q in zip(y,z)]))
    result={'scope':'synthetic only, no teacher fit or distillation','shape':list(h.shape),'projection_fit':1100,'mean_retained_sq_norm':float((norm**2).mean()),'teacher_projection_top10_overlap':overlap(old,new),'projection_ising_top10_overlap':overlap(new,s),'max_field':r,'graph_degree':E.layout()['max_degree'],'span':E.layout()['span'],'cosine_error_bound':True}
    return result
if __name__=='__main__':
    p=ROOT/'experiments/w2e/x2static_large_v1';p.mkdir(parents=True,exist_ok=True);r=fixture();(p/'mapping_fixture.json').write_text(json.dumps(r,indent=2));print(r)
