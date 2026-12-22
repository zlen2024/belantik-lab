"""Standalone exact unary Ising inference. No teacher or network needed."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

ROOT=Path(__file__).resolve().parent

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def affinity(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    midpoint=(a+b)*.5;delta=(a-b)*.5
    return -.5*np.log1p((np.sinh(delta)/np.cosh(midpoint))**2).sum(axis=-1)

def load(root,checkpoint=None):
    config=json.loads((root/'config.json').read_text());chosen=checkpoint or config['default_checkpoint']
    meta=config['checkpoints'][chosen]
    if digest(root/chosen)!=meta['sha256'] or digest(root/'vocab.json')!=config['vocab_sha256'] or digest(root/'graph.json')!=config['graph_sha256']:raise ValueError('Release hash mismatch')
    words=json.loads((root/'vocab.json').read_text());data=load_file(str(root/chosen));fields=data['fields']
    if fields.shape!=(len(words),config['n_spins']) or not np.isfinite(fields).all() or data['ids'].shape!=(len(words),):raise ValueError('Invalid weights')
    return words,fields

def nearest(fields,query,top=10):
    scores=np.empty(len(fields),np.float64)
    for i in range(0,len(fields),4096):scores[i:i+4096]=affinity(fields[query],fields[i:i+4096])
    scores[query]=-np.inf
    return [(int(i),float(scores[i])) for i in np.lexsort((np.arange(len(fields)),-scores))[:top]]

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');s=p.add_subparsers(dest='command',required=True)
    s.add_parser('verify');c=s.add_parser('compare');c.add_argument('left');c.add_argument('right');n=s.add_parser('nearest');n.add_argument('word');n.add_argument('--top',type=int,default=10)
    a=p.parse_args();words,f=load(ROOT,a.checkpoint);index={w:i for i,w in enumerate(words)}
    if a.command=='verify':result={'shape':list(f.shape),'max_abs_field':float(abs(f).max()),'self_affinity':float(affinity(f[0],f[0]))}
    elif a.command=='compare':result={'left':a.left,'right':a.right,'log_overlap':float(affinity(f[index[a.left]],f[index[a.right]]))}
    else:
        if not 1<=a.top<len(words):p.error('top must be between 1 and vocabulary size minus 1')
        result=[{'word':words[i],'log_overlap':v} for i,v in nearest(f,index[a.word],a.top)]
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
