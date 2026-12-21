"""Generate FIT-only targets using the already-selected Qwen7B RRF teacher."""
import json, sys
from pathlib import Path
import numpy as np
from modal_w2e_lexsub_teacher import app, teacher, ROOT, LOCAL, LEX
from word_energy.w2e import lexsub_teacher as T, wikilex as W

OUT=ROOT/'experiments/w2e/qwen_distill_v1'
@app.local_entrypoint()
def fit():
    OUT.mkdir(parents=True,exist_ok=True)
    data=W.load_stage(LEX/'wikilex_pairs.npz'); screen=T.inputs(LOCAL/'screen_input.npz')
    assert np.array_equal(data['fit_allowed'],screen['fit_allowed'])
    rows=np.unique(data['fit_pos'][:,0]);assert screen['fit_allowed'][rows].all()
    q=np.sort(np.random.default_rng(48311).choice(rows,4096,replace=False))
    assert not np.intersect1d(q,screen['val_anchors']).size
    request=OUT/'fit_queries.json';request.write_text(json.dumps(q.tolist()));print('FIT_QUERY_SHA',T.sha(request),flush=True)
    job=teacher.spawn(q.tolist(),'fit');print('FIT_CALL',job.object_id,flush=True)
    result=job.get();assert result['queries']==q.tolist() and result['scope']=='fit'
    assert all(screen['fit_allowed'][np.asarray(r)].all() for r in result['ranks']['rrf'])
    p=OUT/'fit_teacher.json';p.write_text(json.dumps(result));print('FIT_READY',T.sha(p),result['seconds'],flush=True)
