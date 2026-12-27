"""Build hf_release/word2energy from the frozen seed-0 checkpoint. Run with .venv python from projects/word-energy."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
P = Path(__file__).resolve().parents[1]; S = P / "experiments/w2e/sgns_vocab5k_v1"; O = P / "hf_release/word2energy"; sys.path.insert(0, str(S.parent / "sgns_scale_v1"))
import rw
K, M, c = 1.25, 16, 3; ck = S / "runs/reads_D48_K1.25_J1.0_st-14.0_p4792320_s0.npz"; sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
R = json.loads((S / "model_record.json").read_text()); assert sha(ck) == R["links"]["checkpoint_sha256"][ck.name]
e = np.load(ck)["emb"][0]; words = np.load(S / "runs/data/vocab.npz")["words"][:5000].tolist(); g = json.loads((S / "graph.json").read_text())
put = lambda n, o: (O / n).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
assert e.dtype == np.int32; save_file(dict(word_fields=e[0].copy(), context_fields=e[1].copy()), str(O / "model.safetensors"), {"format": "np"})
put("vocab.json", words); put("graph.json", g); q = rw.Q
put("config.json", dict(model="Word2Energy", vocabulary=5000, dimensions=48, wheels=M, dimensions_per_wheel=c, unit=2. ** -14, J=1., K=K, offset=rw.field_f(M, K),
    energy="E(z) = -sum_i f_i z_i - sum_(ij) J_ij z_i z_j, z in {-1,+1}, P ~ exp(-E)", auxiliary_fields=dict(a=q["a0"], b=-q["a0"], c=0., r=0., y=rw.field_f(M, K) / 2 + c * (-.5 * float(np.log(np.cosh(1.))) + q["yb"])),
    training=dict(source="WikiText-103, 12,000 articles", positives=4792320, negatives_per_positive=5, window=5, seed=0, sampler="THRML 0.1.4 block Gibbs, simulator", hub_reads=8, clamped_samples="512 falling to 32", teacher=None), source_checkpoint_sha256=sha(ck)))
F = ["README.md", "config.json", "energy_landscape.html", "graph.json", "model.safetensors", "requirements.txt", "vocab.json", "w2e.py"]
(O / "SHA256SUMS").write_text("".join(f"{sha(O / f)}  {f}\n" for f in F), newline="\n")
# The package must give the training code's own probabilities.
sys.path.insert(0, str(O)); import jax.numpy as jnp; from w2e import Word2Energy, verify
verify(); m = Word2Energy(); i, j = np.random.default_rng(3).integers(0, 5000, (2, 300)); a = np.array([m.pair(words[x], words[y]) for x, y in zip(i, j)])
b = np.asarray(rw.readout(jnp.asarray(e[0][i] * 2. ** -14, jnp.float32), jnp.asarray(e[1][j] * 2. ** -14, jnp.float32), K, c)); print("max difference from training code", abs(a - b).max()); assert abs(a - b).max() < 1e-4
print("no-evidence value", 1 / 6)
