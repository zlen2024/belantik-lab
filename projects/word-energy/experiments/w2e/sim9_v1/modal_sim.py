"""PAID when run through Modal. One T4 container per arm, at most 8, retries=0, one input per container, checkpoint on a Volume every 4 chunks.
  python modal_sim.py --part final                 free: prints arms, expected cost, worst case and the files that would be sent
  modal run --detach modal_sim.py --part final --yes      paid: launches after the budget check
  modal run modal_sim.py --part final --fetch             free of GPU: copies finished tables from the Volume and checks their sha256
Sent: code, teacher rows as numbers, banned pairs as row numbers. Not sent: words, benchmark or dev scores, sentences, secrets."""
import json, sys, time, hashlib, subprocess, math; from pathlib import Path
USD_S = .000150 + 2 * .0000131 + 4 * .00000222                      # modal.com/pricing, read 26 Dec 2026: T4 + 2 cores + 4 GiB
CAP, MAX_ARMS, ATTEMPTS, START, GAP = 6.2176, 8, 2, 180, 150             # phase cap in USD; startup limit and longest checkpoint gap, seconds
PAIRS = 28e6                                                         # Track B decides: 28e6 or 14e6
UPDATE = "pool:sampled"                                             # Track C: pool.py copied beside this file; sampled(key, h, g, y, K, S), integers only
LR = {1.25: -18, 0.: -16}                                          # one unit = 2^lr. Track C/D decide; None blocks the launch
BASE = dict(D=96, update=UPDATE, b=2., s=.7, tau=2, half=.5, k=300)
T0 = dict(s=1.8, half=.3, cap=.5)                                    # Track D: fully tuned no-chain control
arm = lambda K=1.25, seed=0, pairs=None, **k: dict(BASE, **{**dict(K=K, seed=seed, pairs=pairs or PAIRS, lr=LR[K]), **k})
name = lambda part, a: f"{part}_K{a['K']}_J{float(a.get('J', 1))}{'_shuf' * a.get('shuffle', 0)}_D{a['D']}_p{a['pairs'] / 1e6:g}M_s{a['seed']}"
PARTS = dict(pilot=[arm(pairs=4.67e6)],                              # 5,000 rows: 4,500 frequent + the dev words
             final=[arm(seed=s) for s in range(3)] + [arm(0., seed=s, **T0) for s in range(3)] + [arm(pairs=4.67e6, J=0.), arm(pairs=4.67e6, shuffle=1)],
             soft=[arm(seed=s, s=1.2, lr=-17) for s in (1, 2, 3)],
             lut=[arm(0., seed=s, s=1.2, lr=-17, update="pool_lut:sampled") for s in (1, 2, 3)],
             agr=[arm(0., seed=s, s=1.2, lr=-21, pairs=56e6, update="agree:sampled") for s in (1, 2, 3)] + [arm(0., seed=1, s=1.2, lr=-21, pairs=4.67e6, J=0., update="agree:sampled")],   # sim10_v1: balanced gate, agreement readout
             fin=[arm(0., seed=s, s=1.2, lr=-17, pairs=56e6, update="pool_lut:sampled") for s in (1, 2, 3)])   # sim9_final: teacher_v3, final_* pairs banned
# sim9_v2: softer target, exact lr .8 = one unit 2^-17
SEC48 = {1.25: 255.6, 0.: 101.8}                                     # slowest recorded T4 seconds, D = 48, 4,669,440 pairs, own-rule reads
def pilot_scale():
    """measured / predicted T4 seconds of the pilot; 1 before the pilot"""
    f = OUT / f"{name('pilot', PARTS['pilot'][0])}.json"; i = json.loads(f.read_text()) if f.exists() else None; return i["seconds"] / (SEC48[i["K"]] * i["pairs"] / 4669440 * i["D"] / 48) if i else 1.
def expected(a):
    if a["update"].startswith(("pool_lut", "agree")): return 60 + 8.4 * a["pairs"] / 245760             # measured on the three 28M runs: 7.58 s per chunk of 245,760 pairs plus overhead
    return SEC48[a["K"]] * pilot_scale() * a["pairs"] / 4669440 * a["D"] / 48 + 60       # linear in D and pairs: an inference until the pilot; 60 s set-up
def limit(a): return int(math.ceil((1.25 * expected(a) + 60) / 30) * 30)
def worst(a): return (limit(a) + 60 + START) * USD_S                  # hard Modal timeout + longest startup, one attempt
def preempted(a): return worst(a) + (ATTEMPTS - 1) * (START + GAP + 60) * USD_S      # Modal restarts a preempted input itself, even with retries=0

ROOT = "/w/projects/word-energy"; E2 = "experiments/w2e"; VOL = "w2e-sim9"
if __name__ == "__main__" or not Path(ROOT).exists():
    H = Path(__file__).resolve().parent; P = next(p for p in H.parents if (p / E2 / "sgns_distill_v1/distill.py").exists()); S9 = P / E2 / "sim9_v1"; OUT = H / "runs"; LEDGER = H / "budget.json"
def files(part):
    """[(local, path in the container)]: everything that leaves the laptop, besides this file"""
    r = [(P / f, f"{ROOT}/{f}") for f in ["scripts/w2e_z1_layout.py", f"{E2}/sgns_count_v1/eng.py", f"{E2}/sgns_vocab5k_v1/big.py", f"{E2}/sgns_distill_v1/distill.py"] + [f"{E2}/sgns_scale_v1/{f}" for f in ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json")]]
    r += [(H / "sim.py", f"{ROOT}/{E2}/sim9_v1/sim.py"), (OUT / f"payload_{part}.npz", f"{ROOT}/{E2}/sim9_v1/payload.npz")]; u = H / (UPDATE.split(":")[0] + ".py")
    if part in ("lut", "fin"): r += [(H / "pool_lut.py", f"{ROOT}/{E2}/sim9_v1/pool_lut.py")]
    if part == "agr": r += [(S9.parent / "sim10_v1/agree.py", f"{ROOT}/{E2}/sim9_v1/agree.py")]
    return r + ([(u, f"{ROOT}/{E2}/sim9_v1/{u.name}")] if ":" in UPDATE and u.exists() else [])
def payload(part, teacher=None):
    """X (float16) and banned row pairs. No words. pilot: 4,500 frequent rows + the words of the two dev lists (their scores are not read)."""
    import numpy as np; fin = part in ("fin", "agr"); z = np.load(teacher or (S9.parent / "sim9_v3/runs/teacher_v3.npz" if fin else S9 / "runs/teacher_default.npz")); X, w = z["X"], z["words"].tolist(); b = np.load(S9.parent / "sim9_final/runs/banned_final.npy" if fin else S9 / "runs/banned_pairs.npy")
    if part == "pilot":
        ix = {x: i for i, x in enumerate(w)}; q = [l.split("\t")[:2] for n in ("mturk287", "simverb") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; dev = [ix[x] for p in q for x in p if x in ix]
        r = np.array(sorted(set(range(4500)) | set(dev))); inv = np.full(len(w), -1); inv[r] = np.arange(len(r)); X, b = X[r], inv[b]; b = b[(b >= 0).all(1)]; np.save(OUT / "pilot_rows.npy", r)
    OUT.mkdir(exist_ok=True); np.savez(OUT / f"payload_{part}.npz", X=X.astype(np.float16), banned=b.astype(np.int32)); return X.shape
def ledger(): return json.loads(LEDGER.read_text()) if LEDGER.exists() else dict(cap_usd=CAP, entries=[])
def spent(L): return sum(e["usd"] for e in L["entries"])             # an open launch counts at its worst case until its result is back
def plan(part):
    A = [(name(part, a), a) for a in PARTS[part]]; A = [(n, a) for n, a in A if not (OUT / f"{n}.npy").exists()]; L = ledger(); left = L["cap_usd"] - spent(L); w = sum(worst(a) for _, a in A); wp = sum(preempted(a) for _, a in A)
    for n, a in A: print(f"  {n:44s} expected {expected(a):5.0f} s  USD {expected(a) * USD_S:.2f}   hard timeout {limit(a) + 60:5d} s  worst USD {worst(a):.2f}")
    print(f"  {len(A)} arms: expected USD {sum(expected(a) for _, a in A) * USD_S:.2f}, sum(timeout x rate) with startup {w:.2f}, with one preemption each {wp:.2f}; left under the cap {left:.2f} of {L['cap_usd']:.2f}")
    bad = [m for m, t in (("nothing to run", not A), (f"more than {MAX_ARMS} arms", len(A) > MAX_ARMS), ("worst case is over the remaining budget", wp >= left), ("learning rate not chosen (LR has None)", any(a["lr"] is None for _, a in A)), (f"{UPDATE.split(':')[0]}.py missing", ":" in UPDATE and not (H / (UPDATE.split(":")[0] + ".py")).exists())) if t]
    return A, w, wp, bad
def committed(fs):
    """code that is sent must be in the last commit, so that model_record.links.code_commit is true"""
    c = [str(f) for f, _ in fs if f.suffix != ".npz"] + [str(Path(__file__).resolve())]; g = lambda *a: subprocess.run(["git", "-C", str(P), *a], capture_output=True, text=True); return g("ls-files", "--error-unmatch", *c).returncode == 0 and g("diff", "--quiet", "HEAD", "--", *c).returncode == 0, g("rev-parse", "HEAD").stdout.strip()

if __name__ != "__main__":                                           # imported by `modal run` or by the container
    import modal
    app = modal.App("w2e-sim9"); vol = modal.Volume.from_name(VOL, create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
    if modal.is_local():
        part_ = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "final"; assert part_ in PARTS, part_
        if "--fetch" not in sys.argv: payload(part_)
        image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"])
        for f, r in files(part_):
            if f.exists(): image = image.add_local_file(f, r)

    @app.function(image=image, gpu="T4", cpu=2, memory=4096, timeout=600, startup_timeout=START, retries=0, max_containers=3, single_use_containers=True, scaledown_window=2, volumes={"/vol": vol})
    def train(n, a, limit_s, launch):
        sys.path.insert(0, f"{ROOT}/{E2}/sim9_v1"); import jax, sim; assert jax.default_backend() == "gpu"
        return sim.job(n, a, f"{ROOT}/{E2}/sim9_v1/payload.npz", f"/vol/{launch.split('@')[0]}", limit_s, launch, max_attempts=ATTEMPTS, commit=vol.commit)

    def pull(part, tag):
        for n in [name(part, a) for a in PARTS[part]]:
            f = OUT / f"{n}.npy"
            if f.exists(): continue
            try: i = json.loads(b"".join(vol.read_file(f"{tag}/{n}.json"))); raw = b"".join(vol.read_file(f"{tag}/{n}.npy"))
            except Exception as e: print("not finished", n, type(e).__name__, flush=True); continue
            assert hashlib.sha256(raw).hexdigest() == i["sha256"], n; f.write_bytes(raw); f.with_suffix(".json").write_text(json.dumps(i)); print("saved", n, i["status"], i["wall"], "s", flush=True)

    @app.local_entrypoint()
    def main(part: str, yes: bool = False, fetch: bool = False):
        fs = files(part); tag = hashlib.sha256(b"".join(f.read_bytes() for f, _ in fs) + json.dumps(PARTS[part]).encode()).hexdigest()[:12]      # Volume folder: same code, data and settings only
        if fetch: return pull(part, tag)
        pull(part, tag); A, w, wp, bad = plan(part); ok, commit = committed(fs)
        if part != "pilot" and not ok: bad.append("code is not committed")
        if not yes: bad.append("--yes is missing")
        assert not bad, "NOT LAUNCHED: " + "; ".join(bad)
        launch = f"{tag}@{int(time.time())}"; L = ledger(); L["entries"].append(dict(launch=launch, part=part, commit=commit, usd=round(wp, 4), state="open", arms=[n for n, _ in A])); LEDGER.write_text(json.dumps(L, indent=1)); print("launch", launch, flush=True)
        calls = [(n, a, train.with_options(timeout=limit(a) + 60).spawn(n, a, limit(a), launch)) for n, a in A]; usd = 0.
        for n, a, c in calls:
            try: i = c.get(); u = (i["wall"] + 60) * USD_S; print("done", n, i["status"], i.get("device"), i["wall"], "s", flush=True)
            except Exception as e: u = preempted(a); print("FAILED", n, repr(e)[:300], flush=True)      # no retry; counted at its worst case
            usd += u
        L = ledger(); e = next(e for e in L["entries"] if e["launch"] == launch); e.update(usd=round(usd, 4), state="closed (estimate from seconds, bill not checked)"); LEDGER.write_text(json.dumps(L, indent=1)); pull(part, tag); print("USD about", round(usd, 3), flush=True)
else:
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "final"; print("DRY RUN, nothing is sent or paid. part =", part); print("payload rows x dims", payload(part)); A, w, wp, bad = plan(part)
    for f, r in files(part): print(f"  send {f.stat().st_size / 1e6:7.3f} MB  {f.relative_to(P)}  ->  {r}")
    print("blocked by:", bad or "nothing (add --yes with modal run)")
