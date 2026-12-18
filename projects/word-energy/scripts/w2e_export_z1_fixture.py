"""Export a 14-p-bit known-answer test for an eventual Z1 backend."""
from pathlib import Path
import itertools
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e.portable_embedding import EnergyEmbedding
from scipy.special import logsumexp

OUT=ROOT/"models/word2energy-v1"
model=EnergyEmbedding(OUT)
program=model.pair_ising("bank","money")
selected=list(range(6))+[128]+list(range(149,155))+[277]
remap={n:i for i,n in enumerate(selected)}
mask=np.array([i in remap and j in remap for i,j in program["edges"]])
edges=np.array([(remap[i],remap[j]) for i,j in program["edges"][mask]])
bias=program["bias"][selected]
weights=program["weights"][mask]
spins=np.array(list(itertools.product([-1,1],repeat=14)),dtype=np.float64)
logw=spins@bias+(spins[:,edges[:,0]]*spins[:,edges[:,1]])@weights
logz=logsumexp(logw)
p=np.exp(logw-logz)
means=p@spins
pairmeans=p@(spins[:,edges[:,0]]*spins[:,edges[:,1]])
fixture={"words":["bank","money"],"block":0,"beta":1.0,"encoding":"-1,+1",
         "energy":"minus bias times spin minus symmetric edge coupling times spins",
         "bias":bias.tolist(),"edges":edges.tolist(),"coupling":weights.tolist(),
         "coordinates":program["coordinates"][selected].tolist(),
         "color":program["color"][selected].tolist(),"states_enumerated":len(spins),
         "exact":{"log_partition":float(logz),"spin_means":means.tolist(),"edge_means":pairmeans.tolist()}}
(OUT/"fixture_14spin.json").write_text(json.dumps(fixture,indent=2),encoding="utf-8")
print("14 spin fixture",len(edges),"edges; probability sum",p.sum(),flush=True)
