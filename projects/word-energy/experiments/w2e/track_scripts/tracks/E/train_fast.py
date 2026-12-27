"""train.py's own loop with rw_fast in place of rw.sampled_grad. Refuses to overwrite.
python train_fast.py --D 8 --lr .4 --seed 0 [--s-on 1024 --s-off 512 --s-free 128 --K .5 --J 1 --positives 600000 --shuffle --out DIR]"""
import argparse, functools, hashlib, json, sys
from pathlib import Path
E = Path(__file__).resolve().parent; sys.path.insert(0, str(E))
import numpy as np, rw, rw_fast, train
p = argparse.ArgumentParser(); [p.add_argument(f"--{k}", type=t, default=d) for k, t, d in (("D", int, 8), ("lr", float, .4), ("seed", int, 0), ("K", float, .5), ("J", float, 1.), ("positives", int, 600_000), ("s-on", int, 1024), ("s-off", int, 512), ("s-free", int, 128), ("warm-free", int, 64), ("out", str, str(E / "out")))]
p.add_argument("--shuffle", action="store_true"); a = p.parse_args(); s = dict(S_on=a.s_on, S_off=a.s_off, S_free=a.s_free, warm_free=a.warm_free); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
f = out / (f"fast_D{a.D}_s{a.seed}_lr{a.lr}_K{a.K}_J{a.J}_{a.s_on}-{a.s_off}-{a.s_free}_w{a.warm_free}_p{a.positives}" + ("_shuf" if a.shuffle else "") + ".npz"); assert not f.exists(), f"{f} exists"
rw.sampled_grad = functools.partial(rw_fast.sampled_grad, **s)
emb, info = train.train("wheel", a.D, a.lr, a.seed, a.K, a.positives, True, a.shuffle, True, a.J, True); assert np.isfinite(emb).all()
np.savez(f, emb=emb); info |= dict(schedule=s, sampler="THRML program, rw_fast (xoshiro)", sha256=hashlib.sha256(f.read_bytes()).hexdigest()); f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print("saved", f, info["seconds"])
