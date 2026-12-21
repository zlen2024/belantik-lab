"""Optional local THRML check of the Z1 interchange fixture."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

fixture=json.loads((Path(__file__).parent/"fixture_14spin.json").read_text())
nodes=[SpinNode() for _ in fixture["bias"]]
edges=[(nodes[i],nodes[j]) for i,j in fixture["edges"]]
blocks=[Block([n for n,c in zip(nodes,fixture["color"]) if c==color]) for color in (0,1)]
model=IsingEBM(nodes,edges,jnp.asarray(fixture["bias"]),jnp.asarray(fixture["coupling"]),jnp.array(1.0))
program=IsingSamplingProgram(model,blocks,[])
schedule=SamplingSchedule(n_warmup=128,n_samples=2048,steps_per_sample=1)
read=Block(nodes)

def chain(key):
    keys=jax.random.split(key,3)
    init=[jax.random.bernoulli(keys[i],shape=(len(b.nodes),)) for i,b in enumerate(blocks)]
    return sample_states(keys[2],program,schedule,init,[],[read])[0]

samples=np.asarray(jax.jit(jax.vmap(chain))(jax.random.split(jax.random.key(1804),32)))
spins=2*samples.astype(np.float64)-1
i,j=np.asarray(fixture["edges"]).T
result={"spin_rmse":float(np.sqrt(np.mean((spins.mean(axis=(0,1))-fixture["exact"]["spin_means"])**2))),
        "edge_rmse":float(np.sqrt(np.mean(((spins[:,:,i]*spins[:,:,j]).mean(axis=(0,1))-fixture["exact"]["edge_means"])**2))),
        "chains":32,"samples_per_chain":2048,"warmup":128,"tier":"thrml_simulator"}
print(json.dumps(result,indent=2))
