"""Evaluate final teacher-free Ising ensemble on the historical local dev panel."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/ising_ensemble_v1'
BASE=ROOT/'experiments/w2e/corpus103'

if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
    gold=[set(idx[g] for g in p['gold_in_vocab']) for p in panel];clusters=r0.clusters(panel)
    m=json.loads((DIR/'manifest.json').read_text());s=json.loads((DIR/'student_rankings.json').read_text());t=json.loads((DIR/'teacher_rankings.json').read_text())
    historical=json.loads((BASE/'word2vec300_standard/done.json').read_text());old=np.asarray([historical['mrr_by_anchor'][p['anchor']] for p in panel])
    assert s['anchors']==t['anchors']==anchors and s['student_sha256']==m['student_sha256'] and s['gpu_cpu_probe_parity']
    metrics={};arrays={}
    for name,ranking in list((k,t[k]) for k in ('seed17','seed29','seed43','ensemble'))+[('student',s['student'])]:
        values=np.zeros((len(anchors),3),dtype=np.float64)
        for i,ids in enumerate(ranking):
            if not ids:continue
            if len(ids)!=10 or len(set(ids))!=10 or anchors[i] in ids or min(ids)<0 or max(ids)>=150000:raise ValueError('Invalid ranking')
            match=[j+1 for j,word in enumerate(ids) if word in gold[i]]
            values[i]=[1/min(match) if match else 0.,float(bool(match)),len(match)/len(gold[i])]
        arrays[name]=values[:,0]
        hit_count=int(values[:,1].sum())
        metrics[name]={'MRR10':float(values[:,0].mean()),'hit_count':hit_count,'Recall10':float(values[:,2].mean()),
                       'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],values[:,0].tolist()))}
        print(name,metrics[name]['MRR10'],hit_count,flush=True)
    comparisons={name:ci(arrays['student']-x,clusters) for name,x in [('historical_word2vec',old),('ensemble',arrays['ensemble'])]}
    result={'metrics':metrics,'comparisons':comparisons,'exact_top10_parity':sum(a==b for a,b in zip(s['student'],t['ensemble'])),
            'seed17_MRR_parity_count':int((arrays['seed17']==old).sum()),'common':m['common'],
            'development_win':metrics['student']['MRR10']>historical['MRR10'] and metrics['student']['hit_count']>=20,
            'claim':'fixed teacher-derived Ising ensemble, reused development panel'}
    output=DIR/'evaluation.json';output.write_text(json.dumps(result,indent=2));print('GATE',result['development_win'],comparisons,flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_ising_ensemble_E1') as run:
        config={'manifest':m,'new_training':[json.loads((DIR/f'seed{k}_done.json').read_text()) for k in (29,43)],'code_sha256':sha256_file(ROOT/'word_energy/w2e/ising_ensemble.py')}
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_ensemble_900',energy_convention='E=-h*s, joint log Bhattacharyya with three normalized 300-coordinate members',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta=1, c=.25 fixed',sampler_schedule='exact closed-form partition, Gensim five epochs per member, seeds 17/29/43',seed=29,data_hash=E.CORPUS_SHA,data_split='WT103 train-only, historical WordNet development',graph_summary='900 spin zero used degree, three independent 300-spin groups',limitations='teacher-derived fields, reused panel, physical backend untested'),config)
        for name,row in metrics.items():mlflow.log_metrics({f'{name}_{k}':row[k] for k in ('MRR10','hit_count','Recall10')})
        for p in (output,DIR/'manifest.json',DIR/'seed29_done.json',DIR/'seed43_done.json',DIR/'student_rankings.json',DIR/'teacher_rankings.json',ROOT/'notes/W2E_ISING_ENSEMBLE_PROTOCOL.md',ROOT/'theory/W2EIsingEnsemble.lean'):mlflow.log_artifact(str(p))
        print('MLflow',run.info.run_id,flush=True)
