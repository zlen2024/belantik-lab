"""Bounded paired spectral cap mechanism ablation; no historical panel use."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1];LOCAL=ROOT/'experiments/w2e/lexical_v1';RESULT=LOCAL/'cap_ablation';BASE=Path('/results/e1_lexical_cap_v1')
INIT=Path('/results/e1_rank_v1/exact/selected.npz');INPUTS=Path('/results/e1_lexical_v1/inputs')
image=(modal.Image.from_id('im-XBsJotZ03hrX4GP5jLMTWO').env({'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
       .add_local_file(ROOT/'word_energy/__init__.py','/root/word_energy/__init__.py')
       .add_local_dir(ROOT/'word_energy/w2e','/root/word_energy/w2e',ignore=['**/__pycache__/**'])
       .add_local_file(LOCAL/'lexical_pairs.npz','/input/lexical_pairs.npz')
       .add_local_file(LOCAL/'attribution.txt','/input/attribution.txt'))
volume=modal.Volume.from_name('word2energy-wt103-scale');app=modal.App('word2energy-lexical-cap')

@app.function(image=image,gpu='L4',cpu=4,memory=8192,timeout=600,retries=0,volumes={'/results':volume})
def train(cap:float,seed:int):
    from word_energy.w2e import e1_lexical_cap as C
    volume.reload();return C.train(Path('/input/lexical_pairs.npz'),INIT,INPUTS,cap,seed,BASE/f'cap{cap:.2f}_seed{seed}',volume.commit)

@app.local_entrypoint()
def main():
    sys.path.insert(0,str(ROOT));from word_energy.w2e import e1_lexical_cap as C
    RESULT.mkdir(parents=True,exist_ok=True)
    # Six per cap, interleaved; each job is a fixed endpoint and independent of historical panel.
    arms=[(cap,seed) for seed in (0,*C.SHUFFLE_SEEDS) for cap in C.CAPS]
    jobs={k:train.spawn(*k) for k in arms};print('CAP_CALLS',{str(k):j.object_id for k,j in jobs.items()},flush=True)
    results={}
    for k,j in jobs.items():
        r=j.get();results[k]=r;(RESULT/f'cap{k[0]:.2f}_seed{k[1]}.json').write_text(json.dumps(r,indent=2));print('CAP_DONE',k,r['validation']['MRR10'],r['validation']['hit_count'],r['fraction_singular_near_cap'],flush=True)
    summary=C.compare(LOCAL/'lexical_pairs.npz',results);(RESULT/'interaction.json').write_text(json.dumps(summary,indent=2));print('INTERACTION',summary,flush=True)
