"""Export verified unary Ising checkpoints to standalone Hugging Face releases."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np
from safetensors.numpy import save_file, load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import ising_ensemble as E
EX=ROOT/'experiments/w2e'
RELEASE=ROOT/'hf_release'
MODELS={
 'v2': [('model-wide.safetensors','e1_direct_v1/wide_student.npz','5ee264060976549d6b848ebc544b113752ef3763fc9a701fc8703eded168ebe1',.18272487,22,'E1-D Wide, corpus-derived exploratory checkpoint'),('model.safetensors','wikilex_v1/exact_selected.npz','f7d1cee84b4f6171ed2bb798dd93ffe18382b6feaf7cd80e537f871c516a49a8',.200787,22,'Wikilex validation-selected exact field model')],
 'v3': [('model.safetensors','qwen_distill_v1/selected.npz','e5c727a12ccd97037ecdff7c8e80d87b361878564f251f6845d2332d3045a9fc',.2855291005291006,33,'Qwen7B RRF distillation, epoch 6 selected on lexical validation')],
}

def main():
    vocabulary=json.loads((EX/'corpus103/vocab150k.json').read_text())
    for version,models in MODELS.items():
        folder=RELEASE/f'word2energy-{version}';folder.mkdir(parents=True,exist_ok=True)
        config={'model_family':'Word2Energy unary Ising','version':version,'n_words':149459,'n_spins':900,'beta':1.,'encoding':'{-1,+1}','energy':'E=-sum(h_i*s_i)','readout':'exact log Bhattacharyya affinity; higher is closer','default_checkpoint':'model.safetensors','checkpoints':{}}
        reference=None
        for name,rel,digest,score,hits,desc in models:
            source=EX/rel
            if E.sha(source)!=digest:raise ValueError(f'Wrong checkpoint: {rel}')
            with np.load(source,allow_pickle=False) as f:
                if set(f.files)!={'ids','fields'}:raise ValueError('Unexpected keys')
                ids=f['ids'];fields=f['fields']
            assert fields.shape==(149459,900) and fields.dtype==np.float32 and np.isfinite(fields).all()
            if reference is None:reference=ids.copy()
            assert np.array_equal(reference,ids)
            target=folder/name;save_file({'ids':ids,'fields':fields},str(target),metadata={'format':'np','source_sha256':digest})
            restored=load_file(str(target));assert np.array_equal(ids,restored['ids']) and np.array_equal(fields,restored['fields'])
            config['checkpoints'][name]={'sha256':E.sha(target),'source_npz_sha256':digest,'historical_mrr10':score,'historical_hits_at10':hits,'historical_anchors':60,'description':desc,'max_abs_field':float(abs(fields).max())}
            del restored,fields
        words=[vocabulary[int(i)] for i in reference];assert len(set(words))==len(words)
        (folder/'vocab.json').write_text(json.dumps(words,ensure_ascii=False),encoding='utf-8')
        (folder/'graph.json').write_text(json.dumps(E.layout(),indent=2),encoding='utf-8')
        config['vocab_sha256']=E.sha(folder/'vocab.json');config['graph_sha256']=E.sha(folder/'graph.json')
        (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        shutil.copyfile(ROOT/'scripts/w2e_release_runtime.py',folder/'w2e.py')
        (folder/'requirements.txt').write_text('numpy>=1.26\nsafetensors>=0.4\n',encoding='utf-8')
        print(version, json.dumps(config['checkpoints']),flush=True)

if __name__=='__main__':main()
