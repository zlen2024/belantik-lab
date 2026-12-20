"""Score lexical shared-map checkpoints on historical development panel after lexical validation selection."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/lexical_v1';OLD=ROOT/'experiments/w2e/e1_rank_v1'
if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel];gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];cl=r0.clusters(panel)
    selection=json.loads((DIR/'selection.json').read_text());manifest=json.loads((DIR/'manifest.json').read_text())
    metrics={};arrays={};runs={}
    for arm in ('baseline','exact','quad','shuffled'):
        r=json.loads((DIR/f'{arm}_rankings.json').read_text())
        if r['anchors']!=anchors:raise RuntimeError('Panel mismatch')
        if arm!='baseline':runs[arm]=json.loads((DIR/f'{arm}_done.json').read_text())
        for label,row in r['results'].items():
            if arm!='baseline' and row['checkpoint_sha256']!=runs[arm]['artifacts'][label]['sha256']:raise RuntimeError('Checkpoint mismatch')
            for scope in ('full','fixed'):
                values=np.zeros((len(panel),3),dtype=float)
                for i,ranking in enumerate(row[scope]):
                    if not ranking:continue
                    if len(ranking)!=10 or len(set(ranking))!=10 or anchors[i] in ranking or min(ranking)<0 or max(ranking)>=150000:raise RuntimeError('Invalid ranks')
                    hits=[j+1 for j,w in enumerate(ranking) if w in gold[i]]
                    values[i]=[1/min(hits) if hits else 0.,float(bool(hits)),len(hits)/len(gold[i])]
                name=f'{arm}_{label}_{scope}';arrays[name]=values[:,0]
                metrics[name]={'MRR10':float(values[:,0].mean()),'hit_count':int(values[:,1].sum()),'Recall10':float(values[:,2].mean()),'step':row['step'],
                               'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],values[:,0].tolist()))}
                print(name,metrics[name]['MRR10'],metrics[name]['hit_count'],row['step'],flush=True)
    old=json.loads((OLD/'evaluation.json').read_text())['metrics']['exact_selected_full'];hist=np.array([old['mrr_by_anchor'][p['anchor']] for p in panel]);assert np.array_equal(hist,arrays['baseline_selected_full'])
    comparisons={name:ci(v-arrays['baseline_selected_'+name.rsplit('_',1)[-1]],cl) for name,v in arrays.items() if not name.startswith('baseline')}
    result={'metrics':metrics,'comparisons':comparisons,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),
            'full_stretch':metrics['exact_selected_full']['MRR10']>=.5,'fixed_stretch':metrics['exact_selected_fixed']['MRR10']>=.5,
            'scope':'historical development, lexical source supervision changed, full-vocabulary compiled field-only inference'}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('TARGET',result['full_stretch'],result['fixed_stretch'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_e1_lexical_shared_map') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_900_lexical_shared_map',energy_convention='unary field E=-h*s, exact joint log BC',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1, tau=.005 margin=.005',sampler_schedule='24 full-batch Adam shared low-rank residual, spectral and field projection',seed=4831,data_hash=manifest['stage_sha256'],data_split='CoInCo/SWORDS dev source+identity separated lexical supervision; historical WordNet dev excluded from fit/validation labels',graph_summary='900 independent fields, ideal stride-five Z1 lattice',limitations='contextual lexical label aggregation; historically selected start; shared transform trained conventionally, compiled checkpoint field-only; no hardware'),{'split':manifest,'selection':selection,'runs':runs,'code_sha256':sha256_file(ROOT/'word_energy/w2e/e1_lexical.py')})
        for k,m in metrics.items():mlflow.log_metrics({k+'_'+name:m[name] for name in ('MRR10','hit_count','Recall10')})
        for p in [path,DIR/'manifest.json',DIR/'attribution.txt',DIR/'fit_lists.json',DIR/'selection.json',ROOT/'notes/W2E_E1_LEXICAL_PROTOCOL.md',ROOT/'theory/W2EE1Lexical.lean']+[DIR/f'{a}_done.json' for a in runs]+[DIR/f'{a}_rankings.json' for a in ('baseline','exact','quad','shuffled')]:mlflow.log_artifact(str(p))
        print('MLflow',run.info.run_id,flush=True)
