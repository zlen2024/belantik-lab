from pathlib import Path
import csv, json, zipfile, hashlib, sys, time
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'hf_release'/'word2energy-v3'))
from w2e import load, affinity
D=ROOT/'experiments'/'gaussian_benchmark'/'data'
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def read_delim(path, sep=None):
 rows=[]
 for line in path.read_text(encoding='utf-8-sig').splitlines():
  if not line.strip() or line.startswith('#'):continue
  v=line.strip().split(sep) if sep else line.split()
  if len(v)!=3: raise ValueError((path,line))
  rows.append((v[0].strip().lower(),v[1].strip().lower(),float(v[2])))
 return rows
def read_json(name):
 return [(str(x['term1']).strip().lower(),str(x['term2']).strip().lower(),float(x['value'])) for x in json.loads((D/name).read_text(encoding='utf-8'))]
with zipfile.ZipFile(D/'SimLex-999.zip') as z:
 lines=z.read('SimLex-999/SimLex-999.txt').decode('utf-8-sig').splitlines()
 reader=csv.DictReader(lines,delimiter='\t')
 simlex=[(r['word1'].lower(),r['word2'].lower(),float(r['SimLex999'])) for r in reader]
sets={'SimLex':simlex,'WordSim':read_delim(ROOT/'experiments'/'wordsim353_source.tsv'),'WordSim-S':read_delim(D/'wordsim_similarity.txt'),'WordSim-R':read_delim(D/'wordsim_relatedness.txt'),'MEN':read_json('men3000.json'),'MC':read_json('mc30.json'),'RG':read_delim(D/'RG65.txt',';'),'YP':read_json('yp130.json'),'Rel-122':read_json('rel122.json')}
expected={'SimLex':999,'WordSim':353,'WordSim-S':203,'WordSim-R':252,'MEN':3000,'MC':30,'RG':65,'YP':130,'Rel-122':122}
for k,v in sets.items():
 if len(v)!=expected[k]: raise ValueError(f'{k}: got {len(v)}, expected {expected[k]}')
words,fields=load(ROOT/'hf_release'/'word2energy-v3'); idx={w:i for i,w in enumerate(words)}
p=np.load(ROOT/'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz',allow_pickle=False); widx={str(w):i for i,w in enumerate(p['vocab'])}; vectors=p['vectors']
ref={'SimLex':(29.39,32.23),'WordSim':(59.89,65.49),'WordSim-S':(69.86,76.15),'WordSim-R':(53.03,58.96),'MEN':(70.27,71.31),'MC':(63.96,70.41),'RG':(70.01,77.00),'YP':(39.34,42.55),'Rel-122':(49.14,53.74)}
def evaluate(rows,kind):
 gold=np.array([r[2] for r in rows]);
 if kind=='w2e':
  a=fields[[idx[r[0]] for r in rows]];b=fields[[idx[r[1]] for r in rows]];score=affinity(a,b)
 else:
  a=vectors[[widx[r[0]] for r in rows]].astype(np.float64);b=vectors[[widx[r[1]] for r in rows]].astype(np.float64);score=(a*b).sum(axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
 if not np.isfinite(score).all():raise ValueError('nonfinite score')
 return float(spearmanr(gold,score).statistic*100)
results=[]
for name,rows in sets.items():
 ew=[r for r in rows if r[0] in idx and r[1] in idx]; sw=[r for r in rows if r[0] in widx and r[1] in widx];common=[r for r in ew if r[0] in widx and r[1] in widx]
 d={'benchmark':name,'pairs':len(rows),'w2e_pairs':len(ew),'local_sgns_pairs':len(sw),'common_pairs':len(common),'w2e_all':evaluate(ew,'w2e'),'local_sgns_all':evaluate(sw,'sgns'),'w2e_common':evaluate(common,'w2e'),'local_sgns_common':evaluate(common,'sgns'),'paper_sg50':ref[name][0],'paper_gaussian_best50':ref[name][1]};results.append(d);print(json.dumps(d),flush=True)
out={'model':'word2energy-v3 model.safetensors','w2e_sha256':digest(ROOT/'hf_release/word2energy-v3/model.safetensors'),'local_word2vec_sha256':digest(ROOT/'experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz'),'metric':'100 * Spearman rho; W2E exact log Bhattacharyya affinity, SGNS cosine','normalization':'lowercase and strip; OOV pairs excluded, no phrase composition','evaluation':'exploratory; external pretraining and lexical teacher benchmark overlap not ruled out','sources':{'SimLex':'https://www.cl.cam.ac.uk/~fh295/SimLex-999.zip','WordSim':'https://raw.githubusercontent.com/RaRe-Technologies/gensim/develop/gensim/test/test_data/wordsim353.tsv','WordSim splits':'https://github.com/wtimkey/rogue-dimensions/tree/master/word_sim','RG':'https://github.com/wtimkey/rogue-dimensions/tree/master/word_sim/rg-65','others':'https://github.com/andrefs/punuy-datasets'},'files_sha256':{p.name:digest(p) for p in sorted(D.iterdir()) if p.is_file()},'results':results}
(ROOT/'experiments/gaussian_benchmark/results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
