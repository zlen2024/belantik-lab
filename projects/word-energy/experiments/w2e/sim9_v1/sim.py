"""Similarity phase trainer: V = 30,168 words x D = 96 fields, taught by word pairs (see sgns_distill_v1/distill.py for the rule).
New against distill.py: a pluggable update, banned pairs, a checkpoint that refuses a different config, a time limit, and a stop when fields pass 4.
update(key, h, g, y, K, S) -> increments (N, 2D). h, g: fields of the two words; y: integer target 0..8; S: clamped samples.
  integer updates (THRML samples): added to the int32 table, one unit = 2^lr.   exact updates: multiplied by the decaying step lr, float32 table.
  "module:function" (for example Track C's "pool:pooled") is loaded from the folder of this file and is treated as an integer update.
All randomness is a function of (seed, chunk), so a resumed run equals an uninterrupted one on the same backend."""
import os, sys, json, time, hashlib, importlib; from pathlib import Path
H = Path(__file__).resolve().parent; P = next(p for p in H.parents if (p / "experiments/w2e/sgns_distill_v1/distill.py").exists()); sys.path[:0] = [str(H), str(P / "experiments/w2e/sgns_distill_v1")]
import distill as d, numpy as np, jax, jax.numpy as jnp; from distill import big, rw, eng, B, F, c, R
DEF = dict(d.DEF, D=96, update="pooled_exact", lr=.4, pairs=28e6, tau=2, G=d.G, CH=d.CH, ban=1, max_field=4., cap=1.); DEF.pop("arm"); DEF.pop("teacher"); DEF.pop("V")
sha = lambda *a: hashlib.sha256(b"".join(x if isinstance(x, bytes) else x.tobytes() for x in a)).hexdigest()

def pooled_exact(key, h, g, y, K, S): return -d.exact_delta(h, g, y / R, K, True)                                        # mean error over the hubs, exact moments
def own_exact(key, h, g, y, K, S): return -d.exact_delta(h, g, y / R, K, False)                                           # each hub its own error
def w2v(key, h, g, y, K, S): return -jnp.concatenate(B.w2v_grad(B.OFFSET)(None, h, g, y / R), 1)                          # dot product, same pairs
def pooled_reads(key, h, g, y, K, S):
    """THRML samples, sum of (reads - target) over hubs. Plain reference version; Track C's checked function replaces it."""
    k = jax.random.split(key, 3); n = big.hub_reads(k[2], h.shape[1] // c, K, h, g, R); q = F.clamped_moments(k[0], h, g, True, 32, S) - F.clamped_moments(k[1], h, g, False, 0, S)
    return -(n - y[:, None]).sum(1, keepdims=True) * jnp.round(q * S).astype(jnp.int32)
EXACT = dict(pooled_exact=pooled_exact, own_exact=own_exact, w2v=w2v); SAMPLED = dict(pooled_reads=pooled_reads, own_reads=d.sampled)
def resolve(name):
    """(function, integer?, sha256 of an external source file)"""
    if ":" in name: m, f = name.split(":"); m = importlib.import_module(m); return getattr(m, f), True, sha(Path(m.__file__).read_bytes())
    return ({**EXACT, **SAMPLED})[name], name in SAMPLED, None

class Teacher(d.Teacher):
    def __init__(s, X, banned, cf):
        d.G, d.CH = cf["G"], cf["CH"]; X = np.asarray(X, np.float32); V = len(X); banned = np.asarray(banned, np.int64).reshape(-1, 2); assert not len(banned) or (banned.min() >= 0 and banned.max() < V), "banned pair outside the table"
        super().__init__(X, np.linalg.norm(X, axis=1) > 0, cf); s.ban = np.unique(banned.min(1) * V + banned.max(1)); s.sha = sha(X, s.ban)
    def is_banned(s, w, x): q = np.minimum(w, x).astype(np.int64) * s.V + np.maximum(w, x); return np.isin(q, s.ban)
    def draw(s, seed, q):
        w, x, y, m = super().draw(seed, q)
        if s.cf["cap"] != 1:                                         # target ceiling: y = floor(8 * cap * p + u); used by the tuned no-chain control, whose hubs cannot exceed P = .52
            cos = (s.X[w.ravel()] * s.X[x.ravel()]).sum(1) / s.sd; u = np.random.default_rng([seed, 8, q]).random(w.size); y = np.floor(R * s.cf["cap"] / (1 + np.exp(-(cos - s.cf["b"]) / s.cf["s"])) + u).astype(np.int32).reshape(w.shape)
        return [w, x, y, m & ~s.is_banned(w, x) if s.cf["ban"] else m]

def signature(T, cf, ext): return json.dumps(dict(cf=cf, V=T.V, teacher=T.sha, update_sha=ext, jax=jax.__version__, backend=jax.default_backend()), sort_keys=True)
def save(f, **a): t = f.with_name("tmp_" + f.name); np.savez(t, **a); os.replace(t, f)

def train(T, cf, part=None, every=4, stop_at=None, limit_s=None, on_ckpt=None, log=print):
    """Returns (table, info). info["status"]: finished | paused (stop_at or limit_s) | field_limit. part: checkpoint .npz; a paused run continues from it."""
    up, ints, ext = resolve(cf["update"]); D, K, V, CH, G = cf["D"], float(cf["K"]), T.V, cf["CH"], cf["G"]; Q = int(cf["pairs"]) // (G * CH); assert Q > 0 and D % c == 0; sig = signature(T, cf, ext)
    lsb = 2. ** cf["lr"] if ints else 1.; Ss = big.S_of(Q); rw.J = float(cf["J"]); rw.field_f(D // c, K); q0 = used = 0; spent = 0.
    p = np.random.default_rng([cf["seed"], 1]).normal(0, .1, (V, D)); p = np.round(p / lsb).astype(np.int32) if ints else p.astype(np.float32)
    if part and part.exists():
        with np.load(part) as u: assert str(u["sig"]) == sig, f"checkpoint {part.name} belongs to another config, teacher, update or backend"; p, q0, used, spent = u["p"], int(u["q"]), int(u["used"]), float(u["seconds"])
    keys = jax.random.split(jax.random.key(4000 + cf["seed"]), Q * CH); fs = {}; p = jnp.asarray(p); t0 = time.time(); end = min(stop_at or Q, Q); status = "finished"; q = q0; times = []; top = float(abs(p).max()) * lsb
    def make(S):
        def f(p, a):
            w, x, y, m, l, k = a; h, g = p[w], p[x]; e = up(k, h * lsb, g * lsb, y, K, S) * m[:, None]; e = e if ints else e * l; return p.at[w].add(e[:, :D]).at[x].add(e[:, D:]), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    try:
        with eng.patched(True, True):
            while q < end:
                t1 = time.time(); S = int(Ss[q]) if ints else 0; lr = np.zeros(CH) if ints else cf["lr"] * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1); z = T.draw(cf["seed"], q); used += int(z[3].sum())
                if S not in fs: fs[S] = make(S)
                p = jax.block_until_ready(fs[S](p, (*z, jnp.asarray(lr, jnp.float32), keys[q * CH:(q + 1) * CH]))); q += 1; times.append(time.time() - t1); sec = time.time() - t0
                late = limit_s is not None and sec + 1.5 * max(times[-3:]) > limit_s
                if q % every == 0 or q == end or late:
                    top = float(abs(p).max()) * lsb
                    if part: save(part, p=np.asarray(p), q=q, used=used, seconds=spent + sec, sig=sig)
                    if on_ckpt: on_ckpt(q, Q)
                    log(f"{q}/{Q} S={S} max field {top:.2f} {np.median(times):.2f} s/chunk, left {np.median(times) * (Q - q) / 60:.1f} min", flush=True)
                    if top > cf["max_field"]: status = "field_limit"; break
                if late and q < end: break
    finally: rw.J = 1.
    if status == "finished" and q < Q: status = "paused"
    return np.asarray(p), dict(cf, V=V, status=status, chunks_done=q, chunks=Q, pairs_drawn=q * G * CH, pairs_trained=used, max_field=round(top, 3), integer=ints, seconds=round(spent + time.time() - t0, 1), median_chunk_s=round(float(np.median(times)), 3) if times else None, resumed_at=q0, signature_sha256=sha(sig.encode()), device=str(jax.devices()[0]), jax=jax.__version__)
def fields(p, i): return p.astype(np.float32) * (2. ** i["lr"] if i["integer"] else 1)

def job(name, cf, payload, root, limit_s, launch, max_attempts=2, commit=lambda: None, log=print):
    """One arm inside a container (or locally in the test). root: folder on the Volume. Modal restarts a preempted input by itself, so the time and
    the number of attempts of this launch are kept on the Volume; the launch cannot exceed limit_s of work plus one checkpoint gap per attempt."""
    t = time.time(); root = Path(root); root.mkdir(parents=True, exist_ok=True); out, inf, st = root / f"{name}.npy", root / f"{name}.json", root / f"{name}.state.json"; cf = dict(DEF, **cf)
    if out.exists() and inf.exists(): return json.loads(inf.read_text())
    a = json.loads(st.read_text()) if st.exists() else {}; a = a if a.get("launch") == launch else dict(launch=launch, attempts=0, wall=0.); a["attempts"] += 1; before = a["wall"]
    def note(*_): a["wall"] = round(before + time.time() - t, 1); x = st.with_name("tmp_" + st.name); x.write_text(json.dumps(a)); os.replace(x, st); commit()
    note(); left = limit_s - before
    if a["attempts"] > max_attempts or left < 30: return dict(name=name, status="refused", **a)
    with np.load(payload) as z: X, ban = z["X"], z["banned"]
    T = Teacher(X, ban, cf); p, i = train(T, cf, root / f"{name}.part.npz", limit_s=left - (time.time() - t), on_ckpt=note, log=log); i.update(name=name, wall=round(before + time.time() - t, 1), attempts=a["attempts"], teacher_sha256=T.sha)
    if i["status"] == "finished":
        x = out.with_name("tmp_" + out.name); np.save(x, p); os.replace(x, out); i["sha256"] = sha(out.read_bytes()); inf.write_text(json.dumps(i))
    note(); return i
