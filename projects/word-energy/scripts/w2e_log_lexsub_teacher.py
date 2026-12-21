"""MLflow record for frozen lexical substitution teacher screen."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import lexsub_teacher as T
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
DIR=ROOT/'experiments/w2e/lexsub_teacher_v1'
if __name__=='__main__':
    sel=json.loads((DIR/'selection.json').read_text());result=json.loads((DIR/'evaluation.json').read_text());assert result['selection_sha256']==T.sha(DIR/'selection.json')
    records={s:json.loads((DIR/f'{s}.json').read_text()) for s in ('validation','historical')}
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_lexical_substitution_teacher_qwen7b') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='qwen2.5_7b_awq_zero_shot_lexsub',energy_convention='directional generated ranking, RRF with static cosine tail; prospective symmetric energy student',variable_encoding='text and vector teacher, no spins in teacher runtime',beta_temperature_convention='greedy decoding temperature0, RRF rank score',sampler_schedule='fixed zero-shot prompts target-only and eight masked FIT contexts',seed=17,data_hash=T.INPUT_SHA,data_split='512 lexical validation, historical 60 after selection, FIT-only masked context windows',graph_summary='teacher not Z1; proposed 900 unary student',limitations='external pretraining unverified; directional teacher may not fit symmetric student; reused dev'),{'selection':sel,'revision':T.REVISION,'model_id':T.MODEL_ID,'neighbor_sha256':T.NEIGHBOR_SHA,'vector_sha256':T.VECTOR_SHA,'code_sha256':sha256_file(ROOT/'word_energy/w2e/lexsub_teacher.py')})
        for k,v in sel['validation'].items():mlflow.log_metrics({k+'_val_MRR10':v['MRR10'],k+'_val_hits':v['hit_count']})
        for k in ('primary','static'):mlflow.log_metrics({k+'_historical_MRR10':result[k]['MRR10'],k+'_historical_hits':result[k]['hit_count']})
        mlflow.log_metric('distill_gate',float(result['distill_gate']))
        for s,r in records.items():mlflow.log_metric(s+'_output_tokens',r['output_tokens'])
        for f in [DIR/'selection.json',DIR/'evaluation.json',DIR/'validation.json',DIR/'historical.json',ROOT/'notes/W2E_LEXSUB_TEACHER_PROTOCOL.md',ROOT/'theory/W2ELexSubTeacher.lean']:mlflow.log_artifact(str(f))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)
