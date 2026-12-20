"""Measure candidate-list coverage ceiling with no training or remote gold."""
import hashlib,json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/e1_scale_v1'
WIDE=Path('/results/e1_direct_v1/wide/student.npz');OLD=Path('/results/e1_direct_v1/inputs');DIVERSE=Path('/results/e1_scale_v1/inputs')
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO').env({'OPENBLAS_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**']))
volume=modal.Volume.from_name('word2energy-wt103-scale')
app=modal.App('word2energy-wide-coverage-ceiling')

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=600,retries=0,volumes={'/results':volume})
def candidates(anchors):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from word_energy.w2e import e1_direct as D,e1_scale as S,ising_ensemble as E
    volume.reload();ids,fields=S.load_wide(WIDE);old,_,_,eligible,_,_=S.load_inputs(OLD)
    meta=json.loads((DIVERSE/'diverse.json').read_text());file=DIVERSE/'diverse.npz'
    if E.sha(file)!=meta['sha256']:raise RuntimeError('Diverse input mismatch')
    with np.load(file) as f:q,c=f['queries'],f['candidates']
    if not np.array_equal(q,np.flatnonzero(eligible)):raise RuntimeError('Eligible mismatch')
    row={int(i):j for j,i in enumerate(ids)};extra={int(i):j for j,i in enumerate(q)}
    h=jnp.asarray(fields)
    @jax.jit
    def score(i):return D.stable(h[i],h)
    result={'anchors':anchors,'wide':[],'diverse':[],'diverse_augmented':[],'e1_64':[],'eligible':[],'wide_sha256':S.WIDE_SHA,'diverse_sha256':meta['sha256']}
    for a in anchors:
        if a not in row:
            for key in ('wide','diverse','diverse_augmented','e1_64'):result[key].append([])
            result['eligible'].append(False);continue
        i=row[a];s=np.asarray(score(i)).copy();s[i]=-np.inf
        result['wide'].append(ids[np.lexsort((ids,-s))[:1024]].tolist())
        result['e1_64'].append(ids[old[i]].tolist())
        use=i in extra;result['eligible'].append(use)
        result['diverse'].append(ids[c[extra[i]]].tolist() if use else [])
        result['diverse_augmented'].append(ids[c[extra[i]]].tolist() if use else ids[old[i]].tolist())
    return result

@app.local_entrypoint()
def main():
    sys.path.insert(0,str(ROOT));from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[r['anchor']] for r in panel]
    data=candidates.remote(anchors);p=LOCAL/'coverage_lists.json';p.write_text(json.dumps(data,indent=2));print('LISTS_FROZEN',hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
