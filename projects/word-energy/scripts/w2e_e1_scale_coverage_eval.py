"""Local-only oracle coverage ceiling from frozen candidate lists."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e import big,ising_ensemble as E
DIR=ROOT/'experiments/w2e/e1_scale_v1'
if __name__=='__main__':
    _,idx,panel=big.load_panel();anchors=[idx[p['anchor']] for p in panel];gold=[set(idx[w] for w in p['gold_in_vocab']) for p in panel]
    data=json.loads((DIR/'coverage_lists.json').read_text());assert data['anchors']==anchors
    def report(rows,mask=None):
        if mask is None:mask=np.ones(len(rows),bool)
        coverage=[];recall=[]
        for i,r in enumerate(rows):
            if not mask[i]:continue
            if len(set(r))!=len(r) or anchors[i] in r:raise RuntimeError('Invalid list')
            hits=set(r)&gold[i];coverage.append(bool(hits));recall.append(len(hits)/len(gold[i]))
        return {'covered':int(sum(coverage)),'denominator':len(coverage),'ceiling_mrr10':float(np.mean(coverage)),'mean_gold_recall':float(np.mean(recall))}
    results={f'wide_top{k}':report([r[:k] for r in data['wide']]) for k in (10,64,256,1024)}
    results['e1_top64']=report(data['e1_64']);results['diverse128_eligible']=report(data['diverse'],data['eligible']);results['diverse128_or_e1_fallback']=report(data['diverse_augmented'])
    extra=[panel[i]['anchor'] for i,r in enumerate(data['diverse']) if set(r)&gold[i] and not set(data['e1_64'][i])&gold[i]]
    extra_w=[panel[i]['anchor'] for i,r in enumerate(data['diverse']) if set(r)&gold[i] and not set(data['wide'][i][:64])&gold[i]]
    result={'lists_sha256':E.sha(DIR/'coverage_lists.json'),'results':results,'newly_covered_vs_e1_top64':extra,'newly_covered_vs_wide_top64':extra_w,'scope':'post hoc historical panel fixed-list oracle bound'}
    (DIR/'coverage_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
