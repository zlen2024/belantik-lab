"""P38 critic, descriptive only: FIT-dev context gain = (context-off CE) - (held-out cue CE) for the 6000-update arms.
context-off CE: -log sum_z rho_w(z) p(c|w,z), i.e. the other cue is ignored. pw4_* keys only (run_p38 loaders)."""
from pathlib import Path
import io, json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.ising.exact_training import _imports
jax, jnp, _ = _imports(); D, info = Q.load_pw4(); d, _ = Q.make_pw2(D); assert info['keys_read'] == ['pw4_center', 'pw4_cues']
c, u = jnp.asarray(d['dev_center']), jnp.asarray(d['dev_cues']); out = {}
for arm in Q.ARMS:
    F = IBm.make_functions() if arm == 'IB2' else Bm.make_functions(); res = []
    for s in Q.SEEDS:
        with np.load(io.BytesIO((ROOT/'.p38_train'/f'{arm}_{s}.npz').read_bytes())) as z:
            P = {k: jnp.asarray(np.asarray(z[k], np.float64)) for k in z.files}
        l, m = F['cue_logp'](P, c, u); lr = F['log_prior'](P, c) if 'log_prior' in F else jax.nn.log_softmax(P['pi'][c], axis=-1)
        off = float(jnp.mean((-jax.scipy.special.logsumexp(lr[:, :, None] + l, axis=1)*m).sum(-1)/m.sum(-1))); ce = float(F['loss'](P, c, u))
        prior_ent = float(jnp.mean(-(jnp.exp(lr)*lr).sum(-1)))
        res.append({'seed': s, 'ce': ce, 'ctx_off': off, 'gain': off - ce, 'prior_entropy': prior_ent})
    out[arm] = res; print(arm, json.dumps(res))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
