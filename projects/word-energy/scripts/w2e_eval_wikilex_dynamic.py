"""Record validation-gated dynamic negative experiment; historical panel only on pass."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E,wikilex_dynamic as C,wikilex as W
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/wikilex_dynamic_v1';PREV=ROOT/'experiments/w2e/wikilex_v1'
if __name__=='__main__':
    selection=json.loads((DIR/'selection.json').read_text());manifest=json.loads((PREV/'manifest.json').read_text())
    runs={f'{a}_{s}':json.loads((DIR/f'{a}_{s}_done.json').read_text()) for a in C.ARMS for s in C.SEEDS}
    metrics={};comparisons={}
    # Gate is computed before even accessing historical labels.
    if selection['passed']:
        from word_energy.w2e import big,r0
        _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
        gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];clusters=r0.clusters(panel)
        previous=json.loads((PREV/'evaluation.json').read_text())['metrics']
        names=[f'hard_{s}' for s in C.SEEDS]+[f"random_{selection['seeds']['random']}"]
        for name in names:
            r=json.loads((DIR/f'{name}_rankings.json').read_text())
            assert r['anchors']==anchors and r['checkpoint_sha256']==selection['checkpoints'][name]
            for scope in ('full','fixed'):
                vals=[]
                for i,ranking in enumerate(r[scope]):
                    if not ranking:vals.append((0.,0,0.));continue
                    assert len(ranking)==10 and len(set(ranking))==10 and anchors[i] not in ranking
                    hits=[j+1 for j,w in enumerate(ranking) if w in gold[i]]
                    vals.append((1/min(hits) if hits else 0.,int(bool(hits)),len(hits)/len(gold[i])))
                v=np.asarray(vals);key=f'{name}_{scope}';metrics[key]={'MRR10':float(v[:,0].mean()),'hit_count':int(v[:,1].sum()),'Recall10':float(v[:,2].mean()),'epoch':r['epoch'],'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],v[:,0].tolist()))}
                old=previous['exact_17_'+scope]['mrr_by_anchor']
                comparisons[key]=ci(v[:,0]-np.asarray([old[p['anchor']] for p in panel]),clusters)
                print('HISTORICAL',key,metrics[key]['MRR10'],metrics[key]['hit_count'],flush=True)
    primary=f"hard_{selection['seeds']['hard']}_full"
    result={'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),'historical_measured':selection['passed'],'metrics':metrics,'comparisons_vs_v1':comparisons,'primary':primary if selection['passed'] else None,'target_05':metrics[primary]['MRR10']>=.5 if primary in metrics else None}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('GATE',selection['passed'],selection['fixed_epoch6_means'],selection['comparisons'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_wikilex_dynamic_negative') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_900_dynamic_negative',energy_convention='unary E=-h*s, exact log Bhattacharyya',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1 tau=.005 margin=.005',sampler_schedule='six epochs AdamW, V1 exact contrastive loss with 8 dynamic negatives at epochs 1/3',seed=selection['seeds']['hard'],data_hash=manifest['stage_sha256'],data_split='V1 family-isolated FIT labels; dynamic FIT negatives; reused lexical validation',graph_summary='900 unary fields, ideal stride-five Z1 lattice',limitations='FIT mining and matched random frequency replay; repeated validation; classical optimization; hardware unverified'),{'lexical_manifest':manifest,'selection':selection,'code_sha256':sha256_file(ROOT/'word_energy/w2e/wikilex_dynamic.py')})
        for k,v in selection['fixed_epoch6_means'].items():mlflow.log_metric(k+'_validation_MRR10',v)
        mlflow.log_metric('gate_pass',float(selection['passed']))
        for k,m in metrics.items():mlflow.log_metrics({k+'_'+n:m[n] for n in ('MRR10','hit_count','Recall10')})
        for p in [path,DIR/'selection.json',PREV/'manifest.json',PREV/'attribution.txt',ROOT/'notes/W2E_WIKILEX_DYNAMIC_PROTOCOL.md',ROOT/'theory/W2EWikilexDynamic.lean']+list(DIR.glob('*_done.json'))+list(DIR.glob('*_rankings.json')):mlflow.log_artifact(str(p))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)

