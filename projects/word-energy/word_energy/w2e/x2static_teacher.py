"""Screen the released BERT/RoBERTa X2Static embedding tables without lexical labels."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
import numpy as np

SCREEN_SHA='8fd8f158873723a15c6a6a6a8c98b2155e14fe9c93718df2f2a845eb7b28174d'
INIT_SHA='b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2'
MODELS={'bert':('bert_12layer_para.bin','2675c81a4a5faa42483a67cd122b1b78'),
        'roberta':('roberta_12layer_para.bin','324a03b59043496951ae3b120183338f')}
LARGE_MODELS={'roberta24':('roberta_24layer_para.bin','de50e98bb84455ad797b7a646e3b2155'),
              'bert24':('bert_24layer_sent.bin','838601e37ff46b58b082aeb27edbda1c')}
LARGE_SIZES={'roberta24':3104061773,'bert24':3104241207}
RIDGE=.001

def model_spec(model):
    return (MODELS|LARGE_MODELS)[model]

def model_dim(model):
    return 1024 if model in LARGE_MODELS else 768

def sha(path,alg='sha256'):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()

def load_screen(path):
    if sha(path)!=SCREEN_SHA:raise RuntimeError('Wrong screen input')
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def range_download(url,temp,model):
    """Use four disjoint ranges only if the server confirms byte-range semantics."""
    import requests,concurrent.futures
    headers={'User-Agent':'WordEnergy-research/1.0','Accept-Encoding':'identity'}
    with requests.get(url,stream=True,timeout=(45,120),headers={**headers,'Range':'bytes=0-0'}) as probe:
        if probe.status_code!=206:return False
        content=probe.headers.get('Content-Range','')
        if not content.startswith('bytes 0-0/'):return False
        size=int(content.split('/')[1])
    if size<1024:return False
    with temp.open('wb') as f:f.truncate(size)
    def part(lo,hi):
        with requests.get(url,stream=True,timeout=(45,120),headers={**headers,'Range':f'bytes={lo}-{hi-1}'}) as r:
            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{size}':raise RuntimeError('Invalid response range')
            n=0
            with temp.open('r+b') as f:
                f.seek(lo)
                for chunk in r.iter_content(8*1024*1024):
                    if not chunk:continue
                    n+=len(chunk)
                    if n>hi-lo:raise RuntimeError('Range overrun')
                    f.write(chunk)
            if n!=hi-lo:raise RuntimeError('Incomplete range')
        print('DOWNLOAD_PART',model,lo,hi,flush=True)
    blocks=[(i*size//4,(i+1)*size//4) for i in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for j in [pool.submit(part,a,b) for a,b in blocks]:j.result()
    return True
def download(model,path):
    import requests
    name,md5=model_spec(model)
    if path.exists() and sha(path,'md5')==md5:return
    url=f'https://zenodo.org/records/5055755/files/{name}?download=1'
    temp=path.with_suffix('.partial');digest=hashlib.md5();size=0;last=0
    if model in LARGE_MODELS and range_download(url,temp,model):
        if sha(temp,'md5')!=md5:raise RuntimeError('Parallel download MD5 mismatch')
        temp.replace(path);return
    with requests.get(url,stream=True,timeout=(45,120),headers={'User-Agent':'WordEnergy-research/1.0'}) as r:
        r.raise_for_status()
        with temp.open('wb') as f:
            for chunk in r.iter_content(8*1024*1024):
                if not chunk:continue
                f.write(chunk);digest.update(chunk);size+=len(chunk)
                if size-last>=512*1024*1024:print('DOWNLOAD',model,size,flush=True);last=size
    if digest.hexdigest()!=md5:raise RuntimeError(f'Published MD5 mismatch {digest.hexdigest()} ({size} bytes)')
    temp.replace(path)

def extract_released(path,vocab,ids,expected_dim=768):
    import torch
    # Inert substitute for the authors' small nn.Module class. Do not run its code
    # or permit arbitrary pickle globals. The recorded state contains a word map and Embedding.
    class ReleasedWordEmbeddings(torch.nn.Module):
        pass
    aliases={'word_embeddings.word_embeddings':(ReleasedWordEmbeddings,'word_embeddings.word_embeddings'),
             '__main__.word_embeddings':(ReleasedWordEmbeddings,'__main__.word_embeddings'),
             'torch.nn.modules.sparse.Embedding':torch.nn.Embedding,'builtins.set':set,
             '__builtin__.set':set,'collections.OrderedDict':__import__('collections').OrderedDict}
    legacy=False
    try:
        unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(path)
        if set(unsafe)-set(aliases):raise RuntimeError(f'Unexpected checkpoint globals {set(unsafe)-set(aliases)}')
        permitted=[aliases[x] for x in unsafe]
    except ValueError:
        legacy=True
        # 2021 release uses legacy non-ZIP torch.save. Inspect pickle opcodes without execution.
        import pickletools
        names=set()
        with path.open('rb') as f:
            for _ in range(5):
                for op,arg,pos in pickletools.genops(f):
                    if op.name=='GLOBAL':names.add(arg.replace(' ','.'))
                    if op.name=='STACK_GLOBAL':raise RuntimeError('Unsupported dynamic pickle global')
        unsafe=sorted(names)
        permitted=[(ReleasedWordEmbeddings,'word_embeddings.word_embeddings'),
                   (ReleasedWordEmbeddings,'__main__.word_embeddings'),torch.nn.Embedding,set]
    print('CHECKPOINT_GLOBALS',unsafe,flush=True)
    if legacy:
        # Old torch.save stores module persistent IDs, which the current weights-only
        # reader cannot handle. Restrict every class lookup to the reviewed globals.
        import pickle,types,collections
        approved={('word_embeddings','word_embeddings'):ReleasedWordEmbeddings,
                  ('__main__','word_embeddings'):ReleasedWordEmbeddings,
                  ('torch.nn.modules.sparse','Embedding'):torch.nn.Embedding,
                  ('collections','OrderedDict'):collections.OrderedDict,
                  ('torch','FloatStorage'):torch.FloatStorage,
                  ('torch._utils','_rebuild_parameter'):torch._utils._rebuild_parameter,
                  ('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
                  ('builtins','set'):set,('__builtin__','set'):set}
        if set(unsafe)-{f'{m}.{n}' for m,n in approved}:raise RuntimeError('Unapproved legacy checkpoint globals')
        class RestrictedUnpickler(pickle.Unpickler):
            def find_class(self,module,name):
                key=(module,name)
                if key not in approved:raise pickle.UnpicklingError(f'Forbidden class {key}')
                return approved[key]
        def load(f,**kwargs):return RestrictedUnpickler(f,**kwargs).load()
        codec=types.SimpleNamespace(__name__='x2static_restricted_pickle',Unpickler=RestrictedUnpickler,load=load)
        obj=torch.load(path,map_location='cpu',weights_only=False,pickle_module=codec)
    else:
        with torch.serialization.safe_globals(permitted):
            obj=torch.load(path,map_location='cpu',weights_only=True)
    mapping=obj.word2id;weight=obj.embeddings.weight.detach()
    if not isinstance(mapping,dict) or weight.ndim!=2 or weight.shape[1]!=expected_dim:raise RuntimeError('Unexpected released model schema')
    matrix=np.zeros((len(ids),expected_dim),np.float32);covered=np.zeros(len(ids),bool)
    for i,wid in enumerate(ids):
        word=vocab[int(wid)];row=mapping.get(word)
        if row is not None:
            row=int(row)
            if not 0<=row<len(weight):raise RuntimeError('Bad native index')
            matrix[i]=weight[row].numpy();covered[i]=True
    norm=np.linalg.norm(matrix,axis=1);covered&=np.isfinite(matrix).all(1)&(norm>1e-12)
    matrix[covered]/=norm[covered,None];matrix[~covered]=0
    return matrix,covered,{'native_rows':len(weight),'native_dim':int(weight.shape[1]),'unsafe_globals':unsafe,'legacy_restricted':legacy,'torch':str(torch.__version__)}

def complete(matrix,covered,fields,fit):
    """FIT-only ridge to supply missing vocabulary rows; native vectors stay unchanged."""
    source=covered&fit
    if source.sum()<1000:raise RuntimeError('Insufficient eligible native rows')
    X=fields[source].astype(np.float32);Y=matrix[source].astype(np.float32);xm=X.mean(0);ym=Y.mean(0)
    X-=xm;Y-=ym;n=len(X)
    cov=(X.T@X)/n;cross=(X.T@Y)/n
    coef=np.linalg.solve(cov+RIDGE*np.eye(cov.shape[0],dtype=np.float32),cross)
    out=matrix.copy();missing=np.flatnonzero(~covered)
    if len(missing):
        pred=(fields[missing]-xm)@coef+ym;norm=np.linalg.norm(pred,axis=1)
        if not np.isfinite(pred).all() or (norm<=1e-12).any():raise RuntimeError('Invalid OOV prediction')
        out[missing]=pred/norm[:,None]
    return out,{'ridge':RIDGE,'ridge_fit_rows':int(source.sum()),'missing':int((~covered).sum())}

def rank(matrix,queries,eligible,covered=None,top=10):
    eligible=eligible.copy()
    if covered is not None:eligible&=covered
    indices=np.flatnonzero(eligible);ref=matrix[indices]
    ranks=[]
    for lo in range(0,len(queries),32):
        batch=queries[lo:lo+32];scores=matrix[batch]@ref.T
        for j,a in enumerate(batch):
            if covered is not None and not covered[a]:ranks.append([]);continue
            v=scores[j];v[indices==a]=-np.inf
            order=np.lexsort((indices,-v))[:top]
            ranks.append(indices[order].tolist())
    return ranks

def screen(model,source,vocab_path,screen_path,initial,out,commit=lambda:None):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True);data=load_screen(screen_path);ids=data['ids']
    existing=out/'screen.json'
    if existing.exists():
        record=json.loads(existing.read_text())
        if record['model']!=model or sha(out/'vectors.npz')!=record['vector_sha256'] or sha(source,'md5')!=model_spec(model)[1]:raise RuntimeError('Cached teacher result identity mismatch')
        return record
    vocab=json.loads(Path(vocab_path).read_text())
    download(model,source)
    if model in LARGE_SIZES and source.stat().st_size!=LARGE_SIZES[model]:raise RuntimeError('Published source length mismatch')
    commit();print('DOWNLOAD_DONE',model,source.stat().st_size,flush=True)
    matrix,covered,meta=extract_released(source,vocab,ids,model_dim(model))
    if sha(initial)!=INIT_SHA:raise RuntimeError('Wrong E1-R checkpoint')
    with np.load(initial,allow_pickle=False) as f:
        assert np.array_equal(ids,f['ids']);fields=f['fields']
    hybrid,completion=complete(matrix,covered,fields,data['fit_allowed'])
    vector_path=out/'vectors.npz';np.savez(vector_path,ids=ids,vectors=hybrid,covered=covered)
    q=data['val_anchors'];eligible=data['eval_allowed']
    result={'model':model,'source_md5':model_spec(model)[1],'source_sha256':sha(source),'source_bytes':source.stat().st_size,'vector_sha256':sha(vector_path),
        'coverage':{'all':int(covered.sum()),'eligible':int((covered&eligible).sum()),'eligible_total':int(eligible.sum()),'val_queries':int(covered[q].sum()),
                    'val_total':len(q),'fit':int((covered&data['fit_allowed']).sum())},'model_meta':meta,'completion':completion,
        'validation_anchors':q.tolist(),'native':rank(matrix,q,eligible,covered),'hybrid':rank(hybrid,q,eligible),'seconds':time.monotonic()-start}
    if model in LARGE_MODELS:result['covered_bits']=np.packbits(covered).tobytes().hex()
    (out/'screen.json').write_text(json.dumps(result,indent=2));commit();return result

def historical(model,vector_path,anchors,expected,out,commit=lambda:None):
    if sha(vector_path)!=expected:raise RuntimeError('Teacher identity mismatch')
    with np.load(vector_path,allow_pickle=False) as f:ids,vec,covered=f['ids'],f['vectors'],f['covered']
    row={int(w):i for i,w in enumerate(ids)};known=[row[a] for a in anchors if a in row]
    native=rank(vec,np.asarray(known),np.ones(len(ids),bool),covered);hybrid=rank(vec,np.asarray(known),np.ones(len(ids),bool))
    result={'model':model,'vector_sha256':expected,'anchors':anchors,'native':[],'hybrid':[]};j=0
    for a in anchors:
        if a in row:
            result['native'].append(ids[native[j]].tolist());result['hybrid'].append(ids[hybrid[j]].tolist());j+=1
        else:
            result['native'].append([]);result['hybrid'].append([])
    (out/'historical.json').write_text(json.dumps(result,indent=2));commit();return result





