"""Verify downloaded E1-R fields and run one teacher-free THRML diagnostic."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E,e1_scale as S,e1_rank as R
from w2e_ising_ensemble_standalone import sample_fixture
DIR=ROOT/'experiments/w2e/e1_rank_v1';WIDE=ROOT/'experiments/w2e/e1_direct_v1/wide_student.npz'
VOCAB=ROOT/'experiments/w2e/corpus103/vocab150k.json'

if __name__=='__main__':
    kind=sys.argv[1];arm='exact';path=DIR/f'{arm}_{kind}.npz';done=json.loads((DIR/f'{arm}_done.json').read_text())
    if E.sha(path)!=done['artifacts'][kind]['sha256']:raise RuntimeError('Checkpoint mismatch')
    ids,h=S.load_wide(WIDE)
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'ids','fields'};new_ids,fields=f['ids'],f['fields']
    assert np.array_equal(ids,new_ids) and fields.shape==h.shape and np.isfinite(fields).all()
    drift=np.linalg.norm(fields-h,axis=1);assert drift.max()<=R.RADIUS+1e-6
    vocab=json.loads(VOCAB.read_text());index={vocab[i]:j for j,i in enumerate(ids)};graph=E.layout();(DIR/'graph.json').write_text(json.dumps(graph))
    result={'label':f'{arm}_{kind}','sha256':E.sha(path),'keys':['ids','fields'],'shape':list(fields.shape),'max_drift':float(drift.max()),'max_field':float(abs(fields).max()),
            'teacher_required':False,'graph_degree':0,'graph_span':graph['span'],
            'examples':{w:[vocab[ids[i]] for i in E.rank_fields(fields,index[w])] for w in ('bank','music','spring','rock')},
            'thrml':sample_fixture(fields[index['bank']],fields[index['money']])}
    (DIR/f'{arm}_{kind}_standalone.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
