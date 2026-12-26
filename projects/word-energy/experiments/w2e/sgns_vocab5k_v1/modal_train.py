"""PAID: needs the user's yes. One T4 container per run; a run resumes from its part file on the volume.
modal run modal_train.py --probe                 speed of one K=1.25 run (3 chunks), prints the projected cost of everything
modal run --detach modal_train.py --yes          all missing sampled arms of PROTOCOL.md
Only TRAIN tokens and code leave the laptop. DEV is scored locally by collect.py; TEST does not exist yet."""
import json, sys, time
from pathlib import Path
import modal
USD_S = .000150 + 2 * .0000131 + 4 * .00000222; W = "/w/projects/word-energy/experiments/w2e"; app = modal.App("w2e-sgns-vocab5k")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    H = Path(__file__).resolve().parent; X = H.parent; P = X.parents[1]; image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"]).add_local_file(P / "scripts/w2e_z1_layout.py", "/w/projects/word-energy/scripts/w2e_z1_layout.py").add_local_file(X / "sgns_count_v1/eng.py", f"{W}/sgns_count_v1/eng.py")
    for f in ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json"): image = image.add_local_file(X / "sgns_scale_v1" / f, f"{W}/sgns_scale_v1/{f}")
    for f in ("big.py", "pipe.py", "runs/data/tok_train.bin", "runs/data/art_train.npy", "runs/data/vocab.npz"): image = image.add_local_file(H / f, f"{W}/sgns_vocab5k_v1/{f}")
vol = modal.Volume.from_name("w2e-sgns-vocab5k", create_if_missing=True)
JOBS = [(s, k, 1., False) for k in (1.25, 0.) for s in (0, 1, 2)] + [(0, 1.25, 0., False), (0, 1.25, 1., True)]

@app.function(image=image, gpu="T4", cpu=2, memory=4096, timeout=3 * 3600, retries=1, max_containers=8, volumes={"/out": vol})
def train(seed, K, J, shuffle, limit):
    sys.path.insert(0, f"{W}/sgns_vocab5k_v1"); import io, jax, big as G, numpy as np; from pipe import Pairs
    assert jax.default_backend() == "gpu"; i = dict(arm="reads", seeds=[seed], K=K, step=-14., D=48, J=J, shuffle=shuffle, positives=4792320); f = Path("/out") / ("part_" + G.name(i) + ".npz"); t = time.time()
    e, i = G.train(Pairs(G.V), "reads", [seed], K, -14., J=J, shuffle=shuffle, part=None if limit else f, limit=limit); i["wall"] = time.time() - t; b = io.BytesIO(); np.savez_compressed(b, emb=e); return G.name(i), b.getvalue(), i

@app.local_entrypoint()
def main(probe: bool = False, yes: bool = False):
    assert probe or yes, "paid: get the user's yes"
    R = H / "runs"; sys.path.insert(0, str(H))
    if probe:
        a, b = [train.remote(0, 1.25, 1., False, n)[2]["seconds"] for n in (1, 4)]; s = (b - a) / 3 * 117; print(f"K=1.25: {s / 3600:.2f} h, USD {s * USD_S:.2f} per run"); return
    todo = [j for j in JOBS if not (R / f"reads_D48_K{j[1]}_J{j[2]}{'_shuf' * j[3]}_st-14.0_p4792320_s{j[0]}.npz").exists()]; print("runs:", todo)
    for n, raw, i in train.starmap([(*j, 0) for j in todo], order_outputs=False):
        f = R / f"{n}.npz"; assert not f.exists(), f; f.write_bytes(raw); f.with_suffix(".raw.txt").write_text(json.dumps(i)); print(n, round(i["wall"]), "s USD", round((i["wall"] + 60) * USD_S, 2), flush=True)
