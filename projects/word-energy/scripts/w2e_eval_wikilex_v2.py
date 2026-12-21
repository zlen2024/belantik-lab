"""Evaluate V2 fixed checkpoint selection and matched validation ablations."""
import json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,r0,ising_ensemble as E,wikilex as W,wikilex_v2 as V
from word_energy.tracking import RunContract,log_contract,tracking_uri,sha256_file
from w2e_eval_plan_a import ci
DIR=ROOT/'experiments/w2e/wikilex_v2';PREV=ROOT/'experiments/w2e/wikilex_v1'

def family_clusters(data):
    fid=data['family_ids'];anchors=data['val_anchors'];links=defaultdict(set)
    for a,b in data['val_pos']:
        links[int(a)].add(int(fid[a]));links[int(a)].add(int(fid[b]))
    panel=[{'anchor':int(fid[a]),'gold_orig':list(links[int(a)]),'gold_in_vocab':list(links[int(a)])} for a in anchors]
    return r0.clusters(panel)

if __name__=='__main__':
    selection=json.loads((DIR/'selection.json').read_text());manifest=json.loads((PREV/'manifest.json').read_text())
    done={k:json.loads((DIR/f'{k[0]}_{k[1]}_{k[2]}_done.json').read_text()) for k in V.JOBS}
    previous={(a,s):json.loads((PREV/f'{a}_{s}_done.json').read_text()) for a in W.ARMS for s in V.SEEDS}
    data=W.load_stage(PREV/'wikilex_pairs.npz');vclusters=family_clusters(data)
    def rr(r,scope):return np.asarray(r['history'][-1]['validation']['rr'] if scope=='last' else r['selected']['validation']['rr'])
    def mean_rr(runs,scope):return np.mean([rr(r,scope) for r in runs],axis=0)
    old=mean_rr([previous['exact',s] for s in V.SEEDS],'last')
    oldsh=mean_rr([previous['shuffled',s] for s in V.SEEDS],'last')
    validation={}
    for c in V.CONFIGS:
        true=mean_rr([done[c,'exact',s] for s in V.SEEDS],'last')
        sh=mean_rr([done[c,'shuffled',s] for s in V.SEEDS],'last')
        validation[c]={'exact_last':float(true.mean()),'shuffled_last':float(sh.mean()),'exact_minus_v1_last':ci(true-old,vclusters),'true_minus_shuffled':ci(true-sh,vclusters),'interaction_vs_v1':ci((true-sh)-(old-oldsh),vclusters),'selected_mean':selection['validation_means'][c]}
        print('VALIDATION',c,validation[c],flush=True)
    validation['full_minus_wide']=ci(mean_rr([done['full','exact',s] for s in V.SEEDS],'last')-mean_rr([done['wide','exact',s] for s in V.SEEDS],'last'),vclusters)
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel]
    gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel];clusters=r0.clusters(panel)
    previous_metrics=json.loads((PREV/'evaluation.json').read_text())['metrics']
    metrics={};comparisons={}
    for k in selection['rank_jobs']:
        name='_'.join(map(str,k));r=json.loads((DIR/f'{name}_rankings.json').read_text())
        assert r['anchors']==anchors and r['checkpoint_sha256']==selection['checkpoints'][name]
        for scope in ('full','fixed'):
            vals=[]
            for i,ranking in enumerate(r[scope]):
                if not ranking:vals.append((0.,0,0.));continue
                assert len(ranking)==10 and len(set(ranking))==10 and anchors[i] not in ranking
                hits=[j+1 for j,w in enumerate(ranking) if w in gold[i]]
                vals.append((1/min(hits) if hits else 0.,int(bool(hits)),len(hits)/len(gold[i])))
            v=np.asarray(vals);key=f'{name}_{scope}'
            metrics[key]={'MRR10':float(v[:,0].mean()),'hit_count':int(v[:,1].sum()),'Recall10':float(v[:,2].mean()),'epoch':r['epoch'],'mrr_by_anchor':dict(zip([p['anchor'] for p in panel],v[:,0].tolist()))}
            baseline=previous_metrics['exact_17_'+scope]['mrr_by_anchor'];diff=v[:,0]-np.asarray([baseline[p['anchor']] for p in panel])
            comparisons[key]=ci(diff,clusters)
            print('HISTORICAL',key,metrics[key]['MRR10'],metrics[key]['hit_count'],flush=True)
    primary=f"{selection['config']}_exact_{selection['seed']}_full"
    result={'metrics':metrics,'comparisons_vs_v1':comparisons,'validation':validation,'selection':selection,'selection_sha256':E.sha(DIR/'selection.json'),'primary':primary,'target_05':metrics[primary]['MRR10']>=.5}
    path=DIR/'evaluation.json';path.write_text(json.dumps(result,indent=2));print('PRIMARY',primary,metrics[primary]['MRR10'],flush=True)
    import mlflow
    mlflow.set_tracking_uri(tracking_uri());mlflow.set_experiment('word-energy-w2e')
    with mlflow.start_run(run_name='w2e_wikilex_v2_rank_radius_capacity') as run:
        log_contract(mlflow,RunContract(execution_tier='classical',device_class='remote_simulator',model_family='word2energy_independent_900_wiktionary_v2',energy_convention='unary E=-h*s, exact log Bhattacharyya',variable_encoding='spin {-1,+1}',beta_temperature_convention='beta1 tau=.005 margin=.005',sampler_schedule='six epochs AdamW; rank/radius/capacity ablation; exact and quadratic',seed=selection['seed'],data_hash=manifest['stage_sha256'],data_split='frozen Wikilex V1 family-isolated FIT and reused lexical validation',graph_summary='900 unary fields, ideal stride-five Z1 lattice',limitations='repeated lexical validation and historical dev; classical optimization; physical deployment unverified'),{'split':manifest,'selection':selection,'validation':validation,'code_sha256':sha256_file(ROOT/'word_energy/w2e/wikilex_v2.py')})
        for k,m in metrics.items():mlflow.log_metrics({k+'_'+n:m[n] for n in ('MRR10','hit_count','Recall10')})
        for c,v in validation.items():
            if c in V.CONFIGS:mlflow.log_metrics({c+'_val_'+n:v[n] for n in ('exact_last','shuffled_last','selected_mean')})
        for p in [path,PREV/'manifest.json',PREV/'attribution.txt',PREV/'fit_lists.json',DIR/'selection.json',ROOT/'notes/W2E_WIKILEX_V2_PROTOCOL.md',ROOT/'theory/W2EWikilexV2.lean']+list(DIR.glob('*_done.json'))+list(DIR.glob('*_rankings.json')):mlflow.log_artifact(str(p))
        (DIR/'mlflow_run.txt').write_text(run.info.run_id);print('MLflow',run.info.run_id,flush=True)
