"""Record immutable X2Static teacher screen, no model training."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import x2static_teacher as X,big,r0
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/x2static_teacher_v1';PREV=ROOT/'experiments/w2e/wikilex_v1'
if __name__=='__main__':
    sel=json.loads((DIR/'selection.json').read_text());result=json.loads((DIR/'evaluation.json').read_text())
    assert result['selection_sha256']==X.sha(DIR/'selection.json')
    states={m:json.loads((DIR/f'{m}_screen.json').read_text()) for m in X.MODELS}
    _,_,panel=big.load_panel();old=json.loads((PREV/'evaluation.json').read_text())['metrics']['exact_17_full']['mrr_by_anchor']
    oldrr=np.asarray([old[p['anchor']] for p in panel])
    result['historical_hybrid_vs_v1']=ci(np.asarray(result['hybrid']['rr'])-oldrr,r0.clusters(panel))
    result['historical_native_vs_v1']=ci(np.asarray(result['native']['rr'])-oldrr,r0.clusters(panel))
    (DIR/'evaluation.json').write_text(json.dumps(result,indent=2))
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_x2static_teacher_screen') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='x2static_pretrained_static_teacher_screen',energy_convention='teacher cosine compatibility; optional future unary E=-h*s',variable_encoding='real teacher vectors; no spin sampling in teacher screen',beta_temperature_convention='cosine normalized vector score',sampler_schedule='no teacher training; native and FIT-only ridge completion, exhaustive cosine ranking',seed=0,data_hash=X.SCREEN_SHA,data_split='Wikilex FIT-only OOV completion; 512 lexical validation selection; frozen chosen teacher historical dev',graph_summary='teacher 768-d; future student 900 independent fields',limitations='external pretraining provenance not fully controlled; repeated historical dev; teacher not hardware'),{'source':'https://zenodo.org/records/5055755','selection':sel,'models':{m:{k:v for k,v in x.items() if k not in ('native','hybrid','validation_anchors')} for m,x in states.items()},'code_sha256':sha256_file(ROOT/'word_energy/w2e/x2static_teacher.py')})
        for m in X.MODELS:
            for arm in ('native','hybrid'):
                v=sel['validation'][m][arm];mlflow.log_metrics({f'{m}_{arm}_validation_MRR10':v['MRR10'],f'{m}_{arm}_validation_hits':v['hit_count']})
        for arm in ('native','hybrid'):
            v=result[arm];mlflow.log_metrics({f'historical_{arm}_MRR10':v['MRR10'],f'historical_{arm}_hits':v['hit_count']})
        mlflow.log_metric('distill_gate',float(result['distill_gate']))
        for f in [DIR/'evaluation.json',DIR/'selection.json',DIR/'historical.json',ROOT/'notes/W2E_X2STATIC_TEACHER_PROTOCOL.md',ROOT/'theory/W2EX2StaticTeacher.lean']+list(DIR.glob('*_screen.json')):mlflow.log_artifact(str(f))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)
