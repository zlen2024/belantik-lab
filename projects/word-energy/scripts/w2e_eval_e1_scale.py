"""Historical development ranking of predeclared Wide scaling readouts."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/e1_scale_v1';OLD=ROOT/'experiments/w2e/e1_direct_v1'
W=ROOT/'experiments/w2e/corpus103/word2vec300_standard/done.json'

if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
    gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];cl=r0.clusters(panel)
    selection=json.loads((DIR/'selection.json').read_text());wide=json.loads((OLD/'evaluation.json').read_text())['metrics']['wide'];w=json.loads(W.read_text())
    baseline=np.array([wide['mrr_by_anchor'][p['anchor']] for p in panel]);word2vec=np.array([w['mrr_by_anchor'][p['anchor']] for p in panel])
    metrics={'wide_start':wide};done={};comparisons={}
    for a in selection['val']:
        run=json.loads((DIR/f'{a}_done.json').read_text());r=json.loads((DIR/f'{a}_rankings.json').read_text())
        if r['anchors']!=anchors:raise RuntimeError('Panel identity')
        done[a]=run
        for label,m in r['results'].items():
            if m['checkpoint_sha256']!=run['artifacts'][label]['sha256'] or not m['gpu_cpu_probe_parity']:raise RuntimeError('Checkpoint identity')
            values=np.zeros((len(panel),3),dtype=float)
            for i,ranking in enumerate(m['student']):
                if not ranking:continue
                if len(ranking)!=10 or len(set(ranking))!=10 or anchors[i] in ranking or min(ranking)<0 or max(ranking)>=150000:raise RuntimeError('Invalid ranks')
                hits=[j+1 for j,v in enumerate(ranking) if v in gold[i]]
                values[i]=[1/min(hits) if hits else 0.,float(bool(hits)),len(hits)/len(gold[i])]
            name=a+'_'+label;metrics[name]={'MRR10':float(values[:,0].mean()),'hit_count':int(values[:,1].sum()),'Recall10':float(values[:,2].mean()),
                'step':m['step'],'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],values[:,0].tolist()))}
            comparisons[name]={'wide':ci(values[:,0]-baseline,cl),'word2vec':ci(values[:,0]-word2vec,cl)}
            print(name,metrics[name]['MRR10'],metrics[name]['hit_count'],m['step'],flush=True)
    primary='wide_start' if selection['exact']=='wide_start' else selection['exact']+'_selected'
    exact=[k for k in metrics if '_quad' not in k];best=max(exact,key=lambda k:metrics[k]['MRR10'])
    result={'metrics':metrics,'comparisons':comparisons,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),'primary':primary,
            'primary_improved':metrics[primary]['MRR10']>wide['MRR10'],'primary_stretch':metrics[primary]['MRR10']>=.5,
            'exploratory_best_exact':best,'scope':'historical dev, all training selected before gold ranking; Wide start chosen from historical dev'}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('PRIMARY',primary,metrics[primary]['MRR10'],'BEST',best,metrics[best]['MRR10'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_e1_wide_scale_W2') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_ensemble_900_wide_scale',energy_convention='E=-h*s; exact joint log BC endpoint gradient',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1, tau=.005',sampler_schedule='up to 12 projected full batch KL updates, legacy and diversified candidates',seed=4813,data_hash=E.CORPUS_SHA,data_split='WT103 FIT/proxy line hashes; historical dev',graph_summary='900 isolated independent p-bits, stride five',limitations='historical dev used to choose starting Wide, proxy from original pretrain, no hardware'),{'selection':selection,'selection_sha256':result['selection_sha256'],'done':done,'code_sha256':sha256_file(ROOT/'word_energy/w2e/e1_scale.py')})
        for name,row in metrics.items():mlflow.log_metrics({f'{name}_{k}':row[k] for k in ('MRR10','hit_count','Recall10')})
        for p in [path,DIR/'selection.json',ROOT/'notes/W2E_E1_SCALE_PROTOCOL.md']+[DIR/f'{a}_done.json' for a in done]+[DIR/f'{a}_rankings.json' for a in done]+([DIR/'diverse.json'] if (DIR/'diverse.json').exists() else []):mlflow.log_artifact(str(p))
        print('MLflow',run.info.run_id,flush=True)
