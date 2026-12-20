"""Validate downloaded E1-D exact fields and teacher-free THRML readout."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E,e1_direct as D
from w2e_ising_ensemble_standalone import sample_fixture
DIR=ROOT/'experiments/w2e/e1_direct_v1'
INIT=ROOT/'experiments/w2e/ising_ensemble_v1/student.npz'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'

if __name__=='__main__':
    ids,original=D.checkpoint(INIT);vocab=json.loads(VOCAB.read_text());index={vocab[i]:j for j,i in enumerate(ids)}
    graph=E.layout();(DIR/'graph.json').write_text(json.dumps(graph))
    results={}
    for arm in ('adj','wide'):
        path=DIR/f'{arm}_student.npz';done=json.loads((DIR/f'{arm}_done.json').read_text())
        if E.sha(path)!=done['checkpoint_sha256']:raise RuntimeError('Wrong checkpoint')
        with np.load(path,allow_pickle=False) as f:
            assert set(f.files)=={'ids','fields'};new_ids,fields=f['ids'],f['fields']
        assert np.array_equal(new_ids,ids) and fields.shape==original.shape and np.isfinite(fields).all()
        drift=np.linalg.norm(fields-original,axis=1);assert drift.max()<=D.ROW_CAP+1e-6
        result={'sha256':done['checkpoint_sha256'],'keys':['ids','fields'],'shape':list(fields.shape),'max_drift':float(drift.max()),
                'graph_span':graph['span'],'graph_degree':graph['max_degree'],'teacher_required':False}
        if arm=='wide':
            result['examples']={word:[vocab[ids[i]] for i in E.rank_fields(fields,index[word])] for word in ('bank','music','spring','rock')}
            result['thrml']=sample_fixture(fields[index['bank']],fields[index['money']])
        results[arm]=result
    (DIR/'standalone_fixture.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2),flush=True)
