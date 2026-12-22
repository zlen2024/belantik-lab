"""Read only X2Static coverage bitmasks from the prepared volume."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/x2static_teacher_v1';BASE=Path('/results/x2static_teacher_v1')
image=modal.Image.from_id('im-GnEpmnt46UctKoqwwPcim6')
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('wordenergy-x2static-coverage')
@app.function(image=image,cpu=2,memory=2048,timeout=180,volumes={'/results':volume})
def coverage(model,expected):
    import hashlib,numpy as np
    volume.reload();path=BASE/model/'vectors.npz'
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    with np.load(path,allow_pickle=False) as f:m=f['covered']
    return {'count':int(m.sum()),'length':len(m),'bits':np.packbits(m).tobytes().hex()}
@app.local_entrypoint()
def main():
    sys.path.insert(0,str(ROOT))
    import numpy as np
    from word_energy.w2e import wikilex as W
    z=W.load_stage(ROOT/'experiments/w2e/wikilex_v1/wikilex_pairs.npz');gold=z['val_pos']
    jobs={}
    for model in ('bert','roberta'):
        meta=json.loads((LOCAL/f'{model}_screen.json').read_text())
        jobs[model]=coverage.spawn(model,meta['vector_sha256'])
    result={}
    for model,j in jobs.items():
        record=j.get();m=np.unpackbits(np.frombuffer(bytes.fromhex(record['bits']),dtype=np.uint8))[:record['length']].astype(bool)
        assert m.sum()==record['count']
        result[model]={'val_gold_pair_covered':int((m[gold[:,0]]&m[gold[:,1]]).sum()),
                       'val_gold_endpoint_covered':int(m[gold[:,1]].sum()),'val_gold_pairs':len(gold),'val_anchors_with_covered_gold':len(set(gold[m[gold[:,0]]&m[gold[:,1]],0]))}
        print(model,result[model],flush=True)
    (LOCAL/'coverage.json').write_text(json.dumps(result,indent=2))
