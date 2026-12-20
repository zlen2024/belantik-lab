"""Numerical fixture for teacher targets, listwise masking and repeated-token gradient."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import jax
import jax.numpy as jnp
from word_energy.w2e import joint_distill as D,objective_alignment as O
jax.config.update("jax_enable_x64",True)

def main():
    rng=np.random.default_rng(1814)
    rows=jnp.asarray(rng.normal(0,.3,(12,275)))
    w=jnp.asarray([1,1,11]);v=jnp.asarray([[2,3,2,4],[1,2,4,5],[8,9,10,7]])
    mask=jnp.asarray([1.,1.,0.]);temp=.35
    scores=np.asarray(O.joint_score(rows[w,None,:],rows[v]))
    targets=jnp.asarray(.5*D.softmax(scores,temp)+.5*D.softmax(rng.normal(size=scores.shape),.4))
    np.testing.assert_allclose(np.array(targets).sum(1),1,atol=1e-12)
    direct,full=jax.value_and_grad(lambda h:D.list_loss(h[w],h[v],targets,mask,temp))(rows)
    gathered,(dq,dk)=jax.value_and_grad(D.list_loss,argnums=(0,1))(rows[w],rows[v],targets,mask,temp)
    scarf=jnp.zeros_like(rows).at[w].add(dq).at[v].add(dk)
    np.testing.assert_allclose(full,scarf,atol=1e-10)
    np.testing.assert_allclose(direct,gathered,atol=1e-10)
    norm=jnp.linalg.norm(full,axis=1)
    expected=rows-.02*temp*full*jnp.minimum(1.,(1/temp)/jnp.maximum(norm,1e-20))[:,None]
    actual,loss,_,_=D.make_step(temp)(rows.copy(),w,v,targets,mask)
    np.testing.assert_allclose(actual,expected,atol=1e-10)
    np.testing.assert_array_equal(np.asarray(actual)[[7,8,9,10,11]],np.asarray(rows)[[7,8,9,10,11]])
    cal,achieved=D.fit_temperature(rng.normal(size=(16,96)))
    print("fixture loss",float(loss),"max scatter/update error",float(np.max(np.abs(actual-expected))),
          "entropy calibration",cal,achieved,flush=True)
if __name__=="__main__":main()
