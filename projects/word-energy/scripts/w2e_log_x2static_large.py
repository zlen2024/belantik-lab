"""Register larger teacher screen and gate in local MLflow."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import x2static_teacher as X
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
DIR=ROOT/'experiments/w2e/x2static_large_v1'
if __name__=='__main__':
    selection=json.loads((DIR/'selection.json').read_text());result=json.loads((DIR/'evaluation.json').read_text())
    assert result['selection_sha256']==X.sha(DIR/'selection.json')
    states={m:json.loads((DIR/f'{m}_screen.json').read_text()) for m in X.LARGE_MODELS}
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_x2static_large_teacher_screen') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='x2static_24layer_teacher_screen',energy_convention='normalized cosine teacher compatibility; prospective unary E=-h*s',variable_encoding='real vector, no spin sampling in screening',beta_temperature_convention='cosine only',sampler_schedule='no teacher fit; FIT-only ridge missing-vocab completion and full cosine retrieval',seed=0,data_hash=X.SCREEN_SHA,data_split='Wikilex FIT family isolation, 512 lexical validation and repeated historical development',graph_summary='1024d teacher; proposed FIT-compressed 900 unary fields',limitations='pretraining source overlap not fully assessable; history reused; teacher not hardware'),{'source':'https://zenodo.org/records/5055755','selection':selection,'models':{m:{k:v for k,v in x.items() if k not in ('native','hybrid','validation_anchors','covered_bits')} for m,x in states.items()},'code_sha256':sha256_file(ROOT/'word_energy/w2e/x2static_teacher.py')})
        for m in X.LARGE_MODELS:
            for arm in ('native','hybrid'):
                v=selection['validation'][m][arm];mlflow.log_metrics({f'{m}_{arm}_validation_MRR10':v['MRR10'],f'{m}_{arm}_validation_hits':v['hit_count']})
                h=result['results'][m][arm];mlflow.log_metrics({f'{m}_{arm}_historical_MRR10':h['MRR10'],f'{m}_{arm}_historical_hits':h['hit_count']})
            mlflow.log_metric(m+'_distill_gate',float(result['results'][m]['distill_gate']))
        mlflow.log_metric('distill_gate',float(result['distill_gate']))
        for f in [DIR/'selection.json',DIR/'evaluation.json',DIR/'mapping_fixture.json',ROOT/'notes/W2E_X2STATIC_LARGE_PROTOCOL.md',ROOT/'theory/W2EX2StaticLarge.lean']+list(DIR.glob('*_screen.json'))+list(DIR.glob('*_historical.json')):mlflow.log_artifact(str(f))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)
