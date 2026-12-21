"""Frozen zero-shot lexical-substitution ranking, with full-vocabulary static tail."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,re,time
import numpy as np

INPUT_SHA='1e20c4107972bedf3fb7ef6ed89a50775cb633ed733ed103806df6e297aeab04'
NEIGHBOR_SHA='1c323a067c4c9c2c73c89dd9a6317a0e73c46dd470e7db9336f00b8c10e93c86'
VECTOR_SHA='6418b7afbe376cf09e3eaca2a2934846d76b261db476784c15e99ca3a9a8254e'
MODEL_ID='Qwen/Qwen2.5-7B-Instruct-AWQ'
REVISION='b25037543e9394b818fdfca67ab2a00ecc7dd641'
ARMS=('rrf','context','bare')
PROMPT_SYSTEM='You are an expert English lexical substitution assistant. Your task is to select words that mean the same thing and can replace a target word without substantially changing its meaning.'
PROMPT_BODY=('Target word: {target}\n{contexts}'
    'Return up to 12 distinct one-word English synonyms, ranked with the closest and most substitutable first. '
    'Include common valid senses of the target. Prefer the same part of speech and grammatical form. '
    'Exclude the target itself, purely inflectional variants, associated words, antonyms, proper names, and multiword phrases. '
    'Return only a JSON array of lowercase strings, no explanation.')
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inputs(path):
    if sha(path)!=INPUT_SHA:raise RuntimeError('Input identity mismatch')
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def masked_windows(row,neighbors,ids,vocab,allowed,family,k=8):
    windows=[]
    for ctx in neighbors[row]:
        valid=ctx>=0
        if not valid.any():continue
        cols=ctx[valid]
        if not allowed[cols].all() or np.any(family[cols]==family[row]):raise RuntimeError('Forbidden context family')
        words=[vocab[int(ids[i])] if i>=0 else '…' for i in ctx]
        text=' '.join(words[:4]+['____']+words[4:])
        if text not in windows:windows.append(text)
        if len(windows)==k:break
    return windows

def parse(raw,index,allowed,anchor):
    # Only a JSON array of singleton surface forms is accepted.
    lo=raw.find('[');hi=raw.rfind(']')
    if lo<0 or hi<lo:return [],False
    try:obj=json.loads(raw[lo:hi+1])
    except (json.JSONDecodeError,TypeError):return [],False
    if not isinstance(obj,list) or not all(isinstance(v,str) for v in obj):return [],False
    ranks=[]
    for w in obj[:12]:
        w=w.lower().strip()
        if not re.fullmatch(r'[a-z]+',w) or w not in index:continue
        row=index[w]
        if row!=anchor and allowed[row] and row not in ranks:ranks.append(row)
    return ranks,True

def complete_rank(generated,baseline,top=10):
    result=list(dict.fromkeys([*generated,*baseline]))[:top]
    if len(result)!=top:raise RuntimeError('Incomplete rank')
    return result

def fuse(bare,context,baseline,top=10):
    score={}
    for weight,rank in [(1.,bare),(1.,context),(.5,baseline)]:
        for i,r in enumerate(rank,1):score[r]=score.get(r,0.)+weight/(2+i)
    return sorted(score,key=lambda r:(-score[r],r))[:top]

def full_static_candidates(vectors,queries,allowed,top=64):
    # Exact full candidate dot products, then deterministic ties.
    eligible=np.flatnonzero(allowed);ref=vectors[eligible];out=[]
    for lo in range(0,len(queries),32):
        batch=queries[lo:lo+32];scores=vectors[batch]@ref.T
        for j,a in enumerate(batch):
            v=scores[j];v[eligible==a]=-np.inf
            order=np.lexsort((eligible,-v))[:top];out.append(eligible[order].tolist())
    return out

def evaluate_queries(queries,scope,input_path,neighbor_path,vector_path,vocab_path,cache,out,commit=lambda:None,cache_commit=lambda:None):
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    start=time.monotonic();data=inputs(input_path);ids=data['ids'];vocab=json.loads(Path(vocab_path).read_text())
    queries=np.asarray(queries,np.int32);assert len(set(queries))==len(queries) and np.all((queries>=0)&(queries<len(ids)))
    allowed=data['eval_allowed'] if scope=='validation' else data['fit_allowed'] if scope=='fit' else np.ones(len(ids),bool)
    if not allowed[queries].all():raise RuntimeError('Query not allowed')
    if sha(neighbor_path)!=NEIGHBOR_SHA or sha(vector_path)!=VECTOR_SHA:raise RuntimeError('Context or static vector digest mismatch')
    neighbors=np.load(neighbor_path,mmap_mode='r',allow_pickle=False)
    with np.load(vector_path,allow_pickle=False) as f:assert np.array_equal(f['ids'],ids);vectors=f['vectors']
    baseline=full_static_candidates(vectors,queries,allowed);del vectors
    index={vocab[int(wid)]:i for i,wid in enumerate(ids)}
    windows=[masked_windows(int(a),neighbors,ids,vocab,data['fit_allowed'],data['family_ids']) for a in queries]
    out.mkdir(parents=True,exist_ok=True)
    modelpath=snapshot_download(MODEL_ID,revision=REVISION,cache_dir=str(cache),allow_patterns=['*.safetensors','*.json','*.txt','LICENSE'])
    cache_commit();print('MODEL_READY',MODEL_ID,REVISION,flush=True)
    model=LLM(model=modelpath,tokenizer=modelpath,trust_remote_code=False,dtype='half',quantization='awq',max_model_len=1024,gpu_memory_utilization=.85,max_num_seqs=128,enforce_eager=True,seed=17)
    tokenizer=AutoTokenizer.from_pretrained(modelpath,trust_remote_code=False)
    prompts=[];keys=[]
    for kind in ('bare','context'):
        for i,a in enumerate(queries):
            ctx=''
            if kind=='context' and windows[i]:
                ctx='Example usage windows (____ marks the target):\n'+'\n'.join(windows[i])+'\n'
            text=PROMPT_BODY.format(target=vocab[int(ids[a])],contexts=ctx)
            prompts.append(tokenizer.apply_chat_template([{'role':'system','content':PROMPT_SYSTEM},{'role':'user','content':text}],tokenize=False,add_generation_prompt=True))
            keys.append((kind,i))
    params=SamplingParams(temperature=0.,max_tokens=96,seed=17)
    raw={'bare':[None]*len(queries),'context':[None]*len(queries)}
    generated={'bare':[None]*len(queries),'context':[None]*len(queries)};valid={'bare':0,'context':0}
    output_tokens=0
    for lo in range(0,len(prompts),256):
        batch=model.generate(prompts[lo:lo+256],params,use_tqdm=False)
        for record,(kind,i) in zip(batch,keys[lo:lo+256]):
            text=record.outputs[0].text;raw[kind][i]=text;output_tokens+=len(record.outputs[0].token_ids)
            rank,ok=parse(text,index,allowed,int(queries[i]));generated[kind][i]=rank;valid[kind]+=int(ok)
        print('TEACHER_BATCH',scope,lo+len(batch),len(prompts),flush=True)
    ranked={kind:[complete_rank(g,b) for g,b in zip(generated[kind],baseline)] for kind in ('bare','context')}
    ranked['rrf']=[fuse(a,b,c) for a,b,c in zip(generated['bare'],generated['context'],baseline)]
    rank_digest=hashlib.sha256(json.dumps(ranked,sort_keys=True).encode()).hexdigest()
    result={'scope':scope,'queries':queries.tolist(),'model_id':MODEL_ID,'revision':REVISION,'vector_sha256':VECTOR_SHA,'neighbor_sha256':NEIGHBOR_SHA,
       'ranks':ranked,'generated':generated,'raw':raw,'baseline':baseline,'rank_digest':rank_digest,'valid_json':valid,'mean_windows':float(np.mean(list(map(len,windows)))),'output_tokens':output_tokens,'vllm':str(vllm.__version__),'torch':str(torch.__version__),'seconds':time.monotonic()-start}
    (out/f'{scope}.json').write_text(json.dumps(result,indent=2));commit();return result

def fixture():
    ix={'alpha':0,'beta':1,'gamma':2,'delta':3}
    rank,ok=parse('["Alpha","beta","beta","bad word","gamma","delta"]',ix,np.array([True,True,False,True]),0)
    assert ok and rank==[1,3]
    assert complete_rank([3,1],[2,1,4,5,6,7,8,9,10,11,12])[:3]==[3,1,2]
    assert fuse([4,3],[3,4],[4,3,0,1,2,5,6,7,8,9,10])[0]==4
    return True

