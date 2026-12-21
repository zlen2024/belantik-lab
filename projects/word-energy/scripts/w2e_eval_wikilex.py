"""Score preregistered ranking files and register immutable evidence in MLflow."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E,wikilex as W
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/wikilex_v1'
if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
    gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];clusters=r0.clusters(panel)
    selection=json.loads((DIR/'selection.json').read_text());manifest=json.loads((DIR/'manifest.json').read_text())
    seeds=selection['seed'];runs={f'{a}_{s}':json.loads((DIR/f'{a}_{s}_done.json').read_text()) for a in W.ARMS for s in W.SEEDS}
    names=['baseline_0']+[f'exact_{s}' for s in W.SEEDS]+[f'{a}_{seeds[a]}' for a in ('quad','shuffled')]
    metrics={};arrays={}
    for name in names:
        r=json.loads((DIR/f'{name}_rankings.json').read_text())
        assert r['anchors']==anchors
        expected=selection['checkpoints'][name] if name!='baseline_0' else manifest['initial_sha256']
        assert r['checkpoint_sha256']==expected
        for scope in ('full','fixed'):
            vals=[]
            for i,ranking in enumerate(r[scope]):
                if not ranking:vals.append((0.,0,0.));continue
                assert len(ranking)==10 and len(set(ranking))==10 and anchors[i] not in ranking
                hits=[j+1 for j,w in enumerate(ranking) if w in gold[i]]
                vals.append((1/min(hits) if hits else 0.,int(bool(hits)),len(hits)/len(gold[i])))
            v=np.asarray(vals);key=f'{name}_{scope}';arrays[key]=v[:,0]
            metrics[key]={'MRR10':float(v[:,0].mean()),'hit_count':int(v[:,1].sum()),'Recall10':float(v[:,2].mean()),'epoch':r['epoch'],'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],v[:,0].tolist()))}
            print(key,metrics[key]['MRR10'],metrics[key]['hit_count'],flush=True)
    cmp={k:ci(v-arrays['baseline_0_'+k.rsplit('_',1)[-1]],clusters) for k,v in arrays.items() if not k.startswith('baseline')}
    key=f"exact_{seeds['exact']}_full"
    summary={name:r['selected']['validation']['MRR10'] for name,r in runs.items()}
    result={'metrics':metrics,'comparisons':cmp,'validation':summary,'primary':key,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),'target_05':metrics[key]['MRR10']>=.5}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('PRIMARY',key,metrics[key]['MRR10'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_wikilex_shared_multisynonym') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_900_wiktionary_shared_map',energy_convention='unary E=-h*s, exact log Bhattacharyya',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1 tau=.005 margin=.005',sampler_schedule='six epochs AdamW; PCA192 nonlinear shared residual, field and radial caps',seed=seeds['exact'],data_hash=manifest['stage_sha256'],data_split='Wiktionary source, family-disjoint fit and validation; historical identities excluded',graph_summary='900 unary fields, ideal stride-five Z1 lattice',limitations='historical panel reused, source overlap not excluded universally, simulator/hardware not measured in training'),{'split':manifest,'selection':selection,'validation':summary,'code_sha256':sha256_file(ROOT/'word_energy/w2e/wikilex.py')})
        for k,m in metrics.items():mlflow.log_metrics({k+'_'+n:m[n] for n in ('MRR10','hit_count','Recall10')})
        for k,v in summary.items():mlflow.log_metric(k+'_validation_MRR10',v)
        for p in [path,DIR/'manifest.json',DIR/'attribution.txt',DIR/'fit_lists.json',DIR/'selection.json',ROOT/'notes/W2E_WIKILEX_PROTOCOL.md',ROOT/'theory/W2EWikilex.lean']+[DIR/f'{a}_done.json' for a in runs]+[DIR/f'{a}_rankings.json' for a in names]:mlflow.log_artifact(str(p))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)
