"""Verify selected Qwen-distilled fields and log research runs."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from word_energy.w2e import ising_ensemble as E,qwen_distill as D,wikilex as W
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_ising_ensemble_standalone import sample_fixture
from w2e_eval_wikilex_v2 import family_clusters
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/qwen_distill_v1'
if __name__=='__main__':
    import mlflow
    run=json.loads((DIR/'done.json').read_text());ev=json.loads((DIR/'evaluation.json').read_text())
    path=DIR/'selected.npz';assert E.sha(path)==run['selected_sha']
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)=={'ids','fields'};ids=f['ids'];fields=f['fields']
    assert fields.shape==(149459,900) and np.isfinite(fields).all() and abs(fields).max()<=.500001
    assert np.all(fields[:,768:]==0) and np.max(abs(np.linalg.norm(fields,axis=1)-.5))<1e-6
    vocab=json.loads((ROOT/'experiments/w2e/corpus103/vocab150k.json').read_text());index={vocab[int(i)]:j for j,i in enumerate(ids)}
    graph=E.layout();(DIR/'graph.json').write_text(json.dumps(graph));vision={}
    for word in ('bank','music','spring','rock'):
        vision[word]=[vocab[int(ids[i])] for i in E.rank_fields(fields,index[word])]
    report={'checkpoint_sha256':run['selected_sha'],'shape':list(fields.shape),'max_field':float(abs(fields).max()),'ideal_graph_degree':0,'ideal_graph_span':graph['span'],'examples':vision,'thrml':sample_fixture(fields[index['bank']],fields[index['money']])}
    (DIR/'standalone.json').write_text(json.dumps(report,indent=2));print('STANDALONE',json.dumps(report),flush=True)
    stage=W.load_stage(ROOT/'experiments/w2e/wikilex_v1/wikilex_pairs.npz');val=ci(np.asarray(run['selected_validation']['rr'])-np.asarray(run['history'][0]['validation']['rr']),family_clusters(stage));ev['validation_delta']=val;(DIR/'evaluation.json').write_text(json.dumps(ev,indent=2))
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_qwen7b_rrf_distill_4096') as session:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_900_unary_qwen7b_rrf_distill',energy_convention='E=-h*s; exact log Bhattacharyya affinity',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta=1, rank softmax tau=.005',sampler_schedule='exact partition, Adam residual projection 12 epochs',seed=D.SEED,data_hash=run['stage_sha'],data_split='4096 FIT anchors family-disjoint, reused lexical validation, historical diagnostic',graph_summary='900 unary, degree0, ideal stride-five Z1 layout',limitations='single seed, external pretrained leakage unverified, benchmark reused, physical backend not tested'),{'teacher_run':'0b17c89d230f4addb4fc3d2d2dcdea34','teacher_fit_sha':run['fit_teacher_sha'],'vector_sha':run['vector_sha'],'selection_epoch':run['selected_epoch'],'checkpoint_sha256':run['selected_sha'],'code_sha256':sha256_file(ROOT/'word_energy/w2e/qwen_distill.py'),'device':run['device'],'jax':run['jax']})
        for h in run['history']:
            if 'loss' in h:mlflow.log_metric('loss',h['loss'],step=h['epoch'])
            if 'validation' in h:mlflow.log_metric('val_MRR10',h['validation']['MRR10'],step=h['epoch'])
        for arm in ('static','selected'):mlflow.log_metrics({f'{arm}_historical_MRR10':ev[arm]['MRR10'],f'{arm}_historical_hits':ev[arm]['hits']})
        mlflow.log_metric('selected_val_MRR10',run['selected_validation']['MRR10']);mlflow.log_metric('fit_anchors',run['fit_anchors'])
        for p in (DIR/'done.json',DIR/'evaluation.json',DIR/'rankings.json',DIR/'fit_queries.json',DIR/'standalone.json',DIR/'graph.json',ROOT/'notes/W2E_QWEN_DISTILL_PROTOCOL.md',ROOT/'theory/W2EQwenDistill.lean'):mlflow.log_artifact(str(p))
        (DIR/'mlflow_run.txt').write_text(session.info.run_id);print('TRAIN_RUN',session.info.run_id,flush=True)
    with mlflow.start_run(run_name='w2e_qwen7b_distill_thrml_fixture') as session:
        log_contract(mlflow,RunContract(execution_tier='thrml_simulator',device_class='cpu_gpu_simulator',model_family='word2energy_900_unary_qwen7b_rrf_distill',energy_convention='E=-h*s; thermodynamic integration of unary log Z',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta=1, 8 quadrature nodes',sampler_schedule='single independent block',seed=29043,data_hash=run['stage_sha'],data_split='bank-money diagnostic',graph_summary='900 unary fields, degree 0; ideal layout',limitations='single-pair simulator check; physical chip unverified',chain_count=8,burn_in=32,sample_count=1024),{'checkpoint_sha256':run['selected_sha'],'training_run':(DIR/'mlflow_run.txt').read_text()})
        mlflow.log_metrics({k:report['thrml'][k] for k in ('exact_score','sampled_score','chain_se')});mlflow.log_artifact(str(DIR/'standalone.json'));(DIR/'thrml_mlflow_run.txt').write_text(session.info.run_id);print('THRML_RUN',session.info.run_id,flush=True)
