"""Check D1 teacher-free runtime, ideal Z1 graph, and exact readout parity."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e.joint_embedding import JointEmbedding
from word_energy.w2e import objective_alignment as O, plan_a as A
from w2e_export_v1 import graph
from w2e_z1_layout import certificate, edge

DIR=ROOT/'experiments/w2e/joint_distill_v1'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'

if __name__=='__main__':
    path=DIR/'student.npz'
    done=json.loads((DIR/'done.json').read_text())
    assert A.sha(path)==done['checkpoint_sha256']
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'fields','bias','lam'}
    layout=graph()
    sites=[tuple(p) for p in layout['coordinates'][:149]]
    edges=[(128+b, 6*b+i) for b in range(21) for i in range(6)]
    cert=certificate(sites,{edge(sites[i],sites[j]) for i,j in edges})
    assert cert['sites']==149 and cert['edges']==126 and cert['max_used_degree']==6
    graph_file=DIR/'word_graph.json'
    graph_file.write_text(json.dumps({'coordinates':sites,'edges':edges,'color':layout['color'][:149],
                                     'certificate':cert,'scope':'ideal Z1 offset graph, hardware not measured'},indent=2))
    runtime=JointEmbedding(path,VOCAB,graph_file)
    examples={}
    for word in ('bank','music','spring','rock'):
        near=runtime.nearest(word)
        rows=runtime.fields
        ids=[runtime.index[w] for w,_ in near]
        reference=O.joint_similarity(rows,np.asarray([runtime.index[word]]))[0]
        expected=np.lexsort((np.arange(len(reference)),-np.where(np.arange(len(reference))==runtime.index[word],-np.inf,reference)))[:10]
        assert ids==list(expected), (word,ids,expected)
        np.testing.assert_allclose([v for _,v in near],reference[ids],atol=3e-5)
        examples[word]=near
    left,right='bank','money'
    p=runtime.program(left,right)
    np.testing.assert_allclose(p['bias'],.5*(runtime.program(left)['bias']+runtime.program(right)['bias']))
    np.testing.assert_allclose(p['weights'],.5*(runtime.program(left)['weights']+runtime.program(right)['weights']))
    report={'checkpoint_sha256':done['checkpoint_sha256'],'checkpoint_keys':['fields','bias','lam'],
            'vocabulary_size':len(runtime.vocab),'graph':cert,'exact_rank_parity':True,'examples':examples,
            'scope':'teacher-free classical joint partition readout, ideal Z1 structure only'}
    (DIR/'standalone_fixture.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
