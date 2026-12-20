"""Post-training THRML thermodynamic-integration diagnostic on a fixed example pair."""
import json
from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as jnp
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e.joint_embedding import JointEmbedding

DIR=ROOT/'experiments/w2e/joint_distill_v1'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'
CHAINS=8
WARM=128
SAMPLES=512
NODES=16


def sampler(graph):
    nodes=[SpinNode() for _ in range(149)]
    edges=jnp.asarray(graph['edges'])
    edge_nodes=[(nodes[i],nodes[j]) for i,j in graph['edges']]
    colors=np.asarray(graph['color'])
    blocks=[Block([node for node,i in zip(nodes,colors) if i==color]) for color in (0,1)]
    schedule=SamplingSchedule(n_warmup=WARM,n_samples=SAMPLES,steps_per_sample=1)
    reads=[Block(nodes)]

    def trial(b,j,t,key):
        model=IsingEBM(nodes,edge_nodes,t*b,t*j,jnp.array(1.,dtype=b.dtype))
        program=IsingSamplingProgram(model,blocks,[])
        def chain(k):
            keys=jax.random.split(k,3)
            init=[jax.random.bernoulli(keys[i],shape=(len(block.nodes),)) for i,block in enumerate(blocks)]
            obs=sample_states(keys[2],program,schedule,init,[],reads)[0]
            s=2*obs.astype(b.dtype)-1
            edge=s[:,edges[:,0]]*s[:,edges[:,1]]
            return (s@b + edge@j).mean()
        return jax.vmap(chain)(jax.random.split(key,CHAINS))
    return jax.jit(trial)


if __name__=='__main__':
    model=JointEmbedding(DIR/'student.npz', VOCAB, DIR/'word_graph.json')
    quadrature,weights=np.polynomial.legendre.leggauss(NODES)
    times=(quadrature+1)/2;weights=weights/2
    sample=sampler(model.graph)
    a,b='bank','money'
    result=[]
    for n,words in enumerate(((a,), (b,), (a,b))):
        p=model.program(*words)
        bias=jnp.asarray(p['bias'],dtype=jnp.float32);j=jnp.asarray(p['weights'],dtype=jnp.float32)
        means=np.stack([np.asarray(sample(bias,j,jnp.float32(t),jax.random.fold_in(jax.random.key(1820),n*NODES+i)))
                        for i,t in enumerate(times)])
        integral=weights@means
        row=np.r_[p['bias'][:128],p['weights'],p['bias'][128:]]
        exact=float(model.log_partition(row)-149*np.log(2))
        se=float(integral.std(ddof=1)/np.sqrt(CHAINS))
        result.append({'words':words,'exact_logz_minus_zero':exact,'estimate':float(integral.mean()),'chain_se':se})
    score=result[2]['estimate']-.5*(result[0]['estimate']+result[1]['estimate'])
    se=np.sqrt(result[2]['chain_se']**2+.25*(result[0]['chain_se']**2+result[1]['chain_se']**2))
    report={'device':jax.devices()[0].platform,'jax':jax.__version__,'tier':'THRML CPU simulator post hoc',
            'chains':CHAINS,'warmup':WARM,'samples':SAMPLES,'quadrature_nodes':NODES,'programs':result,
            'exact_joint':model.similarity(a,b),'estimated_joint':score,'chain_se':float(se),
            'scope':'single example pair, not full vocabulary or hardware validation; chain SE excludes quadrature error'}
    (DIR/'thrml_readout_fixture.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
