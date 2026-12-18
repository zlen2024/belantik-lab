"""Export v1 weights and the independent energy-embedding interface to a Hub-ready directory."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file,load_file

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.tracking import sha256_file
from word_energy.w2e.portable_embedding import EnergyEmbedding
from w2e_z1_layout import certificate, edge

OUT=ROOT/"models/word2energy-v1"
BASE=ROOT/"experiments/w2e/corpus103"
CHECKPOINT=BASE/"runs/selector_128_s17_295ca5d31b73/fields.npz"


def graph():
    centers=((0,0),(1,4))
    paired=[((2,1),(-1,3)),((-2,-1),(-3,3)),((4,1),(3,5)),
            ((-1,0),(-1,1)),((2,3),(2,4)),((1,0),(0,4))]
    coordinates=[None]*298
    edges=[]
    for b in range(21):
        c,r=divmod(b,3)
        def translate(p):
            return (p[0]+3+12*c,p[1]+1+11*r)
        for side in range(2):
            base=side*149
            coordinates[base+128+b]=translate(centers[side])
            for i in range(6):
                coordinates[base+6*b+i]=translate(paired[i][side])
    for i,x in enumerate((0,6)):
        coordinates[126+i]=(x,34)
        coordinates[149+126+i]=(x,35)
    for side in range(2):
        base=side*149
        for b in range(21):
            edges.extend([(base+128+b,base+6*b+i) for i in range(6)])
    edges.extend([(i,149+i) for i in range(128)])
    cert=certificate(coordinates,{edge(coordinates[i],coordinates[j]) for i,j in edges})
    assert cert["sites"]==298 and cert["edges"]==380
    return {"coordinates":coordinates,"edges":edges,"color":[sum(x)%2 for x in coordinates],
            "edge_order":"left selector-leaf then right selector-leaf then cross-visible",
            "certificate":cert,"scope":"ideal Z1 offset graph; hardware addressing unverified"}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(CHECKPOINT,allow_pickle=False) as f:
        rows,lam,bias=f["fields"],f["lam"],f["bias"]
    weights={"visible_bias":np.ascontiguousarray(rows[:,:128]),
             "selector_coupling":np.ascontiguousarray(rows[:,128:254].reshape(len(rows),21,6)),
             "selector_bias":np.ascontiguousarray(rows[:,254:]),
             "cross_coupling":np.ascontiguousarray(lam),
             "pair_logit_bias":np.asarray(bias).reshape(1)}
    save_file(weights,str(OUT/"model.safetensors"),metadata={"format":"np","model":"word2energy-v1"})
    for name,value in load_file(str(OUT/"model.safetensors")).items():
        np.testing.assert_array_equal(value,weights[name])
    shutil.copyfile(BASE/"vocab150k.json",OUT/"vocab.json")
    shutil.copyfile(ROOT/"word_energy/w2e/portable_embedding.py",OUT/"energy_embedding.py")
    (OUT/"pair_graph.json").write_text(json.dumps(graph(),indent=2),encoding="utf-8")
    cfg={"model_type":"word2energy_selector_v1","version":"1.0.0","vocab_size":len(rows),
         "visible_spins":128,"selector_spins":21,"selector_leaves":6,"isolated_visible_spins":2,
         "beta":1.0,"energy_sign":"negative fields and symmetric couplings",
         "checkpoint_sha256":sha256_file(CHECKPOINT),"training_tier":"classical_exact",
         "model_sha256":sha256_file(OUT/"model.safetensors"),"vocab_sha256":sha256_file(OUT/"vocab.json")}
    (OUT/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    emb=EnergyEmbedding(OUT)
    rng=np.random.default_rng(1)
    for w,v in [("bank","money"),("river","bank")]:
        p=emb.pair_ising(w,v)
        a,b=rng.choice([-1.,1.],size=(2,149))
        combined=np.r_[a,b]
        e=-p["bias"]@combined-np.sum(p["weights"]*combined[p["edges"][:,0]]*combined[p["edges"][:,1]])
        expected=emb.energy(w,a)+emb.energy(v,b)-np.sum(lam*a[:128]*b[:128])
        np.testing.assert_allclose(e,expected,atol=2e-6)
    print(json.dumps(cfg),flush=True)

if __name__=="__main__":
    main()
