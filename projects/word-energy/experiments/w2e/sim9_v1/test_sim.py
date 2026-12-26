"""Local checks at small size. python test_sim.py old|resume|job|banned [case,case]   (child: a run that is killed without warning after its first checkpoint)"""
import sys, json, os, subprocess, shutil, tempfile; from pathlib import Path; import numpy as np; sys.path.insert(0, str(Path(__file__).resolve().parent)); import sim, jax; sys.path.append(str(sim.H.parent / "C"))      # Track C pool.py until it is copied beside sim.py
P = sim.P / "experiments/w2e/sim9_v1/runs"; V = 600
def data():
    r = np.random.default_rng(0); X = np.load(P / "teacher_default.npz")["X"][:V]; b = np.load(P / "banned_pairs.npy"); b = b[(b < V).all(1)]; return X, np.concatenate([b, r.choice(V, (4000, 2))])
def cf(**k): return dict(sim.DEF, G=64, CH=2, pairs=64 * 2 * 4, D=12, k=50, **k)
CASES = dict(pooled_exact=dict(), own_exact=dict(lr=.8), w2v=dict(lr=.2), reads=dict(update="pooled_reads", lr=-15), reads_K0=dict(update="pooled_reads", lr=-15, K=0.), reads_J0=dict(update="pooled_reads", lr=-15, J=0.), shuffled=dict(shuffle=1)); CASES["pool"] = dict(update="pool:sampled", lr=-15); CASES["own_exact"]["update"] = "own_exact"; CASES["w2v"]["update"] = "w2v"
q = lambda *a, **k: None
if sys.argv[1] == "child":
    sys.argv.pop(1)
    def die(*_): os._exit(9)
    X, b = data(); C = cf(**CASES[sys.argv[2]]); sim.train(sim.Teacher(X, b, C), C, Path(sys.argv[1]), every=2, on_ckpt=die, log=q)
W = Path(tempfile.mkdtemp(prefix="simtest")); X, b = data(); res = {}; WHAT = sys.argv[1]
try:
    if WHAT == "old":
        # 1 same arithmetic as the published trainer when nothing is banned
        d = sim.d; C = cf(ban=0); T = sim.Teacher(X, b, C); a, _ = sim.train(T, C, log=q); D = dict(d.DEF, **{k: C[k] for k in ("D", "lr", "pairs", "tau", "k")}, arm="hostavg", V=V); t = d.Teacher(X.astype(np.float32), np.ones(V, bool), D); e, _ = d.train(t, D, log=q); res["equals_distill_hostavg"] = bool((a == e).all())
        C = cf(ban=0, **CASES["reads"]); C["update"] = "own_reads"; C["lr"] = -13; a, _ = sim.train(sim.Teacher(X, b, C), C, log=q); D.update(arm="reads", lr=-13); e, _ = d.train(d.Teacher(X.astype(np.float32), np.ones(V, bool), D), D, log=q); res["equals_distill_reads"] = bool((a == e).all())
    if WHAT == "resume":
        # 2 kill and resume, every update kind
        for n in (sys.argv[2].split(',') if len(sys.argv) > 2 else CASES):
            k = CASES[n]
            C = cf(**k); T = sim.Teacher(X, b, C); full, i = sim.train(T, C, log=q); f = W / f"{n}.npz"; r = subprocess.run([sys.executable, __file__, "child", str(f), n]); assert r.returncode == 9, r.returncode
            x, j = sim.train(T, C, f, every=2, log=q)
            s = np.random.default_rng([C["seed"], 1]).normal(0, .1, full.shape); moved = float(abs(sim.fields(full, i) - s).max()); res["resume_" + n] = dict(identical=bool((x == full).all()), resumed_at=j["resumed_at"], status=j["status"], pairs_equal=i["pairs_trained"] == j["pairs_trained"], largest_move=round(moved, 4))
        # 3 a checkpoint of another config is refused
        try: C2 = dict(C, seed=1); sim.train(sim.Teacher(X, b, C2), C2, f, log=q); res["refuses_other_config"] = False
        except AssertionError: res["refuses_other_config"] = True
    if WHAT == "job":
        # 4 job(): time limit pauses, a new launch continues, too many attempts are refused, result equals the uninterrupted run
        np.savez(W / "pay.npz", X=X, banned=b); C = cf(**CASES["reads"]); full, _ = sim.train(sim.Teacher(X, b, C), C, log=q); o = W / "vol"; s = [sim.job("a", C, W / "pay.npz", o, 31., "L1", log=q) for _ in range(1)]
        res["job_first"] = s[0]["status"]; st = o / "b.state.json"; o.mkdir(exist_ok=True); st.write_text(json.dumps(dict(launch="L1", attempts=2, wall=5.))); res["job_third_attempt"] = sim.job("b", C, W / "pay.npz", o, 100., "L1", log=q)["status"]; st.write_text(json.dumps(dict(launch="L1", attempts=1, wall=90.))); res["job_time_used_up"] = sim.job("b", C, W / "pay.npz", o, 100., "L1", log=q)["status"]
        _, j = sim.train(sim.Teacher(X, b, C), C, o / "b.part.npz", every=1, limit_s=.001, log=q); res["time_limit"] = (j["status"], j["chunks_done"]); j = sim.job("b", C, W / "pay.npz", o, 100., "L2", log=q); res["job_new_launch"] = dict(status=j["status"], resumed_at=j["resumed_at"], identical=bool((np.load(o / "b.npy") == full).all()), sha_ok=j["sha256"] == sim.sha((o / "b.npy").read_bytes()))
    if WHAT == "banned":
        # 5 banned pairs, real table: none trained on, in either order
        C = dict(cf(), G=6144, CH=40); T = sim.Teacher(X, b, C); s = set(map(tuple, np.sort(b, 1).tolist())); hit = tot = seen = 0
        for k in range(4): w, x, y, m = [z.ravel() for z in T.draw(0, k)]; tt = np.array([(min(u, v), max(u, v)) in s for u, v in zip(w.tolist(), x.tolist())]); hit += int((tt & m).sum()); seen += int(tt.sum()); tot += len(w)
        res["banned"] = dict(drawn=tot, banned_pairs_drawn_and_masked=seen, banned_pairs_trained=hit)
finally: shutil.rmtree(W)
print(json.dumps(res))
