"""Standalone Ising ensemble CLI and small THRML readout diagnostic."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E
DIR=ROOT/'experiments/w2e/ising_ensemble_v1'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'


def sample_fixture(a,b):
    import jax
    import jax.numpy as jnp
    from thrml import Block,SpinNode,SamplingSchedule,sample_states,BlockGibbsSpec,FactorSamplingProgram
    from thrml.models import SpinEBMFactor,SpinGibbsConditional
    nodes=[SpinNode() for _ in range(len(a))];block=Block(nodes)
    spec=BlockGibbsSpec([block],[],{SpinNode:jax.ShapeDtypeStruct((),jnp.bool_)})
    schedule=SamplingSchedule(n_warmup=32,n_samples=1024,steps_per_sample=1)
    ts,weights=np.polynomial.legendre.leggauss(8);ts=(ts+1)/2;weights/=2
    @jax.jit
    def sample(h,t,key):
        program=FactorSamplingProgram(spec,[SpinGibbsConditional()],[SpinEBMFactor([block],h*t)],[])
        def chain(k):
            s=sample_states(k,program,schedule,[jnp.zeros(len(a),dtype=bool)],[],[block])[0]
            return ((2*s.astype(jnp.float32)-1)@h).mean()
        return jax.vmap(chain)(jax.random.split(key,8))
    reports=[]
    for k,h in enumerate((a,b,(a+b)*.5)):
        h=np.asarray(h,dtype=np.float32)
        vals=np.stack([np.asarray(sample(jnp.asarray(h),jnp.float32(t),jax.random.fold_in(jax.random.key(29043),k*8+i))) for i,t in enumerate(ts)])
        estimates=weights@vals;exact=float(E.log_z(h.astype(float))-len(h)*np.log(2))
        reports.append({'estimate':float(estimates.mean()),'exact':exact,'se':float(estimates.std(ddof=1)/np.sqrt(8))})
    score=reports[2]['estimate']-.5*(reports[0]['estimate']+reports[1]['estimate'])
    se=np.sqrt(reports[2]['se']**2+.25*(reports[0]['se']**2+reports[1]['se']**2))
    return {'exact_score':float(E.affinity(a,b)),'sampled_score':score,'chain_se':float(se),'programs':reports,'scope':'post hoc one-pair THRML one-block spin-only model, exact host quadrature reference; no hardware','chains':8,'samples':1024,'quadrature_nodes':8}

if __name__=='__main__':
    meta=json.loads((DIR/'manifest.json').read_text());path=DIR/'student.npz'
    if E.sha(path)!=meta['student_sha256']:raise RuntimeError('Wrong student')
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'ids','fields'};ids,fields=f['ids'],f['fields']
    vocab=json.loads(VOCAB.read_text());index={vocab[i]:j for j,i in enumerate(ids)}
    assert fields.shape==(len(ids),900) and np.isfinite(fields).all()
    (DIR/'graph.json').write_text(json.dumps(E.layout()))
    examples={}
    for word in ('bank','music','spring','rock'):
        if word in index:
            ranking=E.rank_fields(fields,index[word]);examples[word]=[vocab[ids[i]] for i in ranking]
    result={'checkpoint_sha256':meta['student_sha256'],'keys':['ids','fields'],'shape':list(fields.shape),'examples':examples,
            'graph_span':E.layout()['span'],'graph_degree':0,'teacher_files_required':False,
            'thrml':sample_fixture(fields[index['bank']],fields[index['money']])}
    (DIR/'standalone_fixture.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
