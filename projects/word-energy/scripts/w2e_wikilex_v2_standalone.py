"""Verify compiled V2 field-only checkpoint and fixed THRML CPU readout."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E,e1_lexical as L,wikilex_v2 as V
from w2e_ising_ensemble_standalone import sample_fixture
DIR=ROOT/'experiments/w2e/wikilex_v2'
if __name__=='__main__':
    sel=json.loads((DIR/'selection.json').read_text());config,seed=sel['config'],sel['seed'];radius=V.CONFIGS[config][0]
    path=DIR/'exact_selected.npz';expected=sel['checkpoints'][f'{config}_exact_{seed}']
    assert E.sha(path)==expected
    ids,old=L.load_initial(ROOT/'experiments/w2e/e1_rank_v1/exact_selected.npz')
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'ids','fields'}
        fields=f['fields'];assert np.array_equal(ids,f['ids']) and fields.shape==old.shape
    drift=np.linalg.norm(fields-old,axis=1);assert np.isfinite(fields).all() and drift.max()<=radius+2e-6 and abs(fields).max()<=.500001
    vocab=json.loads((ROOT/'experiments/w2e/corpus103/vocab150k.json').read_text());index={vocab[i]:j for j,i in enumerate(ids)};graph=E.layout()
    (DIR/'graph.json').write_text(json.dumps(graph))
    result={'sha256':expected,'config':config,'selected_seed':seed,'shape':list(fields.shape),'max_drift':float(drift.max()),'max_field':float(abs(fields).max()),'graph_degree':0,'graph_span':graph['span'],'teacher_required':False,'examples':{w:[vocab[ids[i]] for i in E.rank_fields(fields,index[w])] for w in ('bank','music','spring','rock')},'thrml':sample_fixture(fields[index['bank']],fields[index['money']])}
    (DIR/'standalone.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
