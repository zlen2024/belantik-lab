"""Local historical development scoring after train-only E1 direct selection."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E,e1_direct as D
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/e1_direct_v1'
E1=ROOT/'experiments/w2e/ising_ensemble_v1'
W=ROOT/'experiments/w2e/corpus103/word2vec300_standard/done.json'

if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
    gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];cl=r0.clusters(panel)
    selection=json.loads((DIR/'selection.json').read_text());e1=json.loads((E1/'evaluation.json').read_text())['metrics']['student'];w=json.loads(W.read_text())
    baseline=np.array([e1['mrr_by_anchor'][p['anchor']] for p in panel]);word2vec=np.array([w['mrr_by_anchor'][p['anchor']] for p in panel])
    metrics={'E1':e1};done={};comparisons={};arrays={'E1':baseline}
    for arm in D.ARMS:
        run=json.loads((DIR/f'{arm}_done.json').read_text());r=json.loads((DIR/f'{arm}_rankings.json').read_text())
        if run['checkpoint_sha256']!=r['student_sha256'] or r['anchors']!=anchors or not r['gpu_cpu_probe_parity']:raise RuntimeError('Identity mismatch')
        done[arm]=run;values=np.zeros((len(panel),3),dtype=float)
        for i,ranking in enumerate(r['student']):
            if not ranking:continue
            if len(ranking)!=10 or len(set(ranking))!=10 or anchors[i] in ranking or min(ranking)<0 or max(ranking)>=150000:raise RuntimeError('Invalid ranks')
            hit=[j+1 for j,v in enumerate(ranking) if v in gold[i]]
            values[i]=[1/min(hit) if hit else 0.,float(bool(hit)),len(hit)/len(gold[i])]
        arrays[arm]=values[:,0]
        metrics[arm]={'MRR10':float(values[:,0].mean()),'hit_count':int(values[:,1].sum()),'Recall10':float(values[:,2].mean()),
                      'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],values[:,0].tolist()))}
        comparisons[arm]={'E1':ci(arrays[arm]-baseline,cl),'word2vec':ci(arrays[arm]-word2vec,cl)}
        print(arm,metrics[arm]['MRR10'],metrics[arm]['hit_count'],run['val_final'],flush=True)
    win=lambda a:metrics[a]['MRR10']>w['MRR10'] and metrics[a]['hit_count']>=20
    result={'metrics':metrics,'comparisons':comparisons,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),
            'primary_win':win(selection['exact']),'exploratory_crossings':[a for a in D.ARMS if win(a)],
            'word2vec_mrr':w['MRR10'],'scope':'historical dev, primary selection fixed via train proxy before dev ranking'}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('PRIMARY',selection['exact'],result['primary_win'],'CROSSINGS',result['exploratory_crossings'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_e1_direct_four_arm') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_ensemble_900_direct',energy_convention='E=-h*s; exact joint log BC endpoint gradient',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1, listwise tau=.005',sampler_schedule='full-batch deterministic KL field refinement, one projected step',seed=4801,data_hash=E.CORPUS_SHA,data_split='WT103 hash-lines 80/20 FIT/proxy; historical dev anchors',graph_summary='900 zero-degree spin fields, ideal Z1 lattice',limitations='train-only proxy split was seen in original E1 pretrain, 60 reused dev, no hardware'),{'selection':selection,'selection_sha256':result['selection_sha256'],'done':done,'trainer_sha256':sha256_file(ROOT/'word_energy/w2e/e1_direct.py')})
        for arm,m in metrics.items():mlflow.log_metrics({f'{arm}_{k}':m[k] for k in ('MRR10','hit_count','Recall10')})
        for p in [path,DIR/'selection.json',DIR/'mined.json',DIR/'counts.json',DIR/'targets.json',ROOT/'notes/W2E_E1_DIRECT_PROTOCOL.md',ROOT/'theory/W2EE1Direct.lean']+[DIR/f'{a}_done.json' for a in D.ARMS]+[DIR/f'{a}_rankings.json' for a in D.ARMS]:mlflow.log_artifact(str(p))
        print('MLflow',run.info.run_id,flush=True)
