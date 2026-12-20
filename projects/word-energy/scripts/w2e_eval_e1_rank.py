"""Local scoring of frozen E1-R ranking results (full and fixed lists separately)."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/e1_rank_v1';OLD=ROOT/'experiments/w2e/e1_direct_v1'

if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel];gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];cl=r0.clusters(panel)
    selection=json.loads((DIR/'selection.json').read_text());manifest=json.loads((DIR/'manifest.json').read_text())
    metrics={};arrays={};runs={}
    for arm in ('wide','exact','quad'):
        r=json.loads((DIR/f'{arm}_rankings.json').read_text())
        if r['anchors']!=anchors:raise RuntimeError('Wrong anchors')
        if arm!='wide':runs[arm]=json.loads((DIR/f'{arm}_done.json').read_text())
        for label,result in r['results'].items():
            if arm!='wide' and result['checkpoint_sha256']!=runs[arm]['artifacts'][label]['sha256']:raise RuntimeError('Checkpoint hash mismatch')
            for scope in ('full','fixed'):
                values=np.zeros((len(panel),3),dtype=float)
                for i,ranking in enumerate(result[scope]):
                    if not ranking:continue
                    if len(ranking)!=10 or len(set(ranking))!=10 or anchors[i] in ranking or min(ranking)<0 or max(ranking)>=150000:raise RuntimeError('Invalid ranks')
                    hits=[j+1 for j,w in enumerate(ranking) if w in gold[i]]
                    values[i]=[1/min(hits) if hits else 0.,float(bool(hits)),len(hits)/len(gold[i])]
                name=f'{arm}_{label}_{scope}';arrays[name]=values[:,0]
                metrics[name]={'MRR10':float(values[:,0].mean()),'hit_count':int(values[:,1].sum()),'Recall10':float(values[:,2].mean()),'step':result['step'],
                               'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],values[:,0].tolist()))}
                print(name,metrics[name]['MRR10'],metrics[name]['hit_count'],result['step'],flush=True)
    old=json.loads((OLD/'evaluation.json').read_text())['metrics']['wide'];hist=np.array([old['mrr_by_anchor'][p['anchor']] for p in panel]);assert np.array_equal(hist,arrays['wide_selected_full'])
    comparisons={name:ci(v-arrays['wide_selected_'+name.rsplit('_',1)[-1]],cl) for name,v in arrays.items() if not name.startswith('wide')}
    result={'metrics':metrics,'comparisons':comparisons,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),'primary_full':metrics['exact_selected_full']['MRR10'],
            'primary_fixed':metrics['exact_selected_fixed']['MRR10'],'full_stretch':metrics['exact_selected_full']['MRR10']>=.5,
            'fixed_stretch':metrics['exact_selected_fixed']['MRR10']>=.5,'scope':'historical development, fixed list rerank pre-generated using corpus; full readout standalone'}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('TARGET',result['full_stretch'],result['fixed_stretch'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_e1_rank_masked_frame') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_ensemble_900_rank',energy_convention='E=-h*s; joint affinity listwise negative margin',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1, tau=.005 margin=.005',sampler_schedule='exact full-batch listwise contrastive field steps',seed=4821,data_hash=E.CORPUS_SHA,data_split='WT103 FIT/proxy hash-lines; reused historical dev',graph_summary='900 zero-degree Ising p-bits',limitations='masked-frame labels weak, prior model dev-selected, fixed-list reranking needs generator, no hardware'),{'source':manifest,'selection':selection,'runs':runs,'code_sha256':sha256_file(ROOT/'word_energy/w2e/e1_rank.py')})
        for k,m in metrics.items():mlflow.log_metrics({k+'_'+name:m[name] for name in ('MRR10','hit_count','Recall10')})
        for p in (path,DIR/'manifest.json',DIR/'selection.json',DIR/'exact_done.json',DIR/'quad_done.json',DIR/'wide_rankings.json',DIR/'exact_rankings.json',DIR/'quad_rankings.json',ROOT/'notes/W2E_E1_RANK_PROTOCOL.md',ROOT/'theory/W2EE1Rank.lean'):mlflow.log_artifact(str(p))
        print('MLflow',run.info.run_id,flush=True)
