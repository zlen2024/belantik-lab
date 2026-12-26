"""SGNS with V=5,000 on the strong hub chain, one-bit integer rule (../sgns_count_v1/onebit.py) and its references on the SAME pairs.
arm: w2v | own (exact gradient) | reads (THRML samples) | surr (exact moments + modelled count noise; used only to choose settings, never as a result).
Pairs of chunk q for seed s come from rng [s, 7, q], so every arm sees the same data and a run can resume at any chunk.
python big.py ARM seed,seed K step(lr or LSB exponent) [D] [positives] [J] [shuffle]"""
import json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H)] + [str(H.parent / p) for p in ("sgns_count_v1", "sgns_scale_v1")]
import blocks as B, eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np
c, V, KN, BATCH, CH = 3, 5000, 5, 1024, 40
NB = int(os.environ.get('NB', 1))          # surr only: independent hub draws per pair
S0 = int(os.environ.get('S0', 512))
WARM = {0.: 8, 1.: 256, 1.25: 512}; TAU_ON = 1.3

def pairs(P, s, q, shuffle):
    r = np.random.default_rng([s, 7, q]); p = P.draw(r, CH * BATCH).reshape(CH, BATCH, 2); n = P.negatives(r, (CH, BATCH, KN))
    if shuffle: p[..., 1] = P.draw(r, CH * BATCH)[:, 1].reshape(CH, BATCH)
    return np.repeat(p[..., 0], KN + 1, 1), np.concatenate([p[..., 1:], n], 2).reshape(CH, -1)

READS = 8; GAP = {0.: 8, 1.: 64, 1.25: 128}     # onebit: the free chain is read 8 times, GAP sweeps apart

def hub_reads(key, M, K, h, g, reads=READS):
    """How many of the reads found y_b = +1, per hub: integers 0..reads. (N, M). J = 0 control as in sgns_chain_v1/chain.py."""
    _, E, w, col, _ = rw.graph(c, 2, M, K); D = M * c; f = rw.node_fields(c, 2, M, K, h, g)
    if rw.J == 0: w = np.where((E >= 5 * D).all(1), w, 0).astype(np.float32); f = f.at[:, 5 * D:5 * D + M].set(rw.field_f(M, K) / 2)
    hubs = set(range(5 * D, 5 * D + M)); f = f.T; prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), f, hubs, 32, "xoshiro"); k = jax.random.split(key, len(bl) + 1)
    st = [jax.random.bernoulli(q, jax.nn.sigmoid(2 * f[np.array(b)])) for q, b in zip(k, bl)]; keep = tuple(j for j, b in enumerate(bl) if b[0] in hubs); obs = F.Count(keep, tuple((len(bl[j]), f.shape[1]) for j in keep))
    out, _ = F.sample_with_observation(k[-1], prog, F.SamplingSchedule(WARM[K], reads, GAP[K]), st, [], obs.init(), obs); got = np.concatenate([bl[j] for j in keep])
    return jnp.concatenate(out)[np.argsort(got)].T.astype(jnp.int32)

def increments(key, h, g, label, K, S):
    """For each read that disagrees with the label, the host adds or subtracts the integer count difference (at most 8 additions, no multiplication)."""
    k = jax.random.split(key, 3); n = hub_reads(k[2], h.shape[1] // c, K, h, g); d = F.clamped_moments(k[0], h, g, True, 32, S) - F.clamped_moments(k[1], h, g, False, 0, S)
    r = jnp.repeat(n - READS * label[:, None].astype(jnp.int32), c, 1); return -jnp.concatenate([r, r], 1) * jnp.round(d * S).astype(jnp.int32), n

def S_of(Q): return np.clip(2 ** np.round(np.log2(np.maximum(S0 * (1 - np.arange(Q) / Q), 1))), S0 // 16, S0).astype(int)

def surr(key, h, g, label, K, S):
    k = jax.random.split(key, 3); D = h.shape[1]; P = rw.marginals(rw.log_R(h, g, c) + rw.field_f(D // c, K), K); bit = (jax.random.uniform(k[0], (NB,) + P.shape) < P).sum(0).astype(jnp.float32)
    a, b, t = jnp.tanh(h), jnp.tanh(g), np.tanh(rw.J); z = 1 + t * a * b; on = jnp.concatenate([(a + t * b) / z, (b + t * a) / z], 1); off = jnp.concatenate([a, b], 1)
    n = (on - off) * S + jnp.sqrt((TAU_ON * (1 - on ** 2) + 1 - off ** 2) * S / 2) * jax.random.normal(k[1], on.shape); r = jnp.repeat(bit - NB * label[:, None], c, 1); return -jnp.round(jnp.concatenate([r, r], 1) * n).astype(jnp.int32), bit

def train(P, arm, seeds, K, step, D=48, positives=4_800_000, J=1., shuffle=False, part=None, limit=None, log=print):
    n = len(seeds); Q = positives // (BATCH * CH); ints = arm in ("reads", "surr"); lsb = 2. ** step if ints else None; label = jnp.tile(jnp.arange(KN + 1) == 0, BATCH * n).astype(jnp.float32); rw.J = J; rw.field_f(D // c, K)
    p0 = np.concatenate([np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)) for s in seeds], 1); p0 = np.round(p0 / lsb).astype(np.int32) if ints else p0.astype(np.float32); q0 = 0
    if part and part.exists():
        with np.load(part) as u: p0, q0 = u["p"], int(u["q"])
    grad = None if ints else B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c)
    def make(S):
        def f(p, a):
            w, x, l, k = a
            if ints: h, g = p[0][w] * lsb, p[1][x] * lsb; d = (increments(k, h, g, label, K, S) if arm == "reads" else surr(k, h, g, label, K, S))[0]
            else: d = -l * jnp.concatenate(grad(None, p[0][w], p[1][x], label), 1)
            return (p[0].at[w].add(d[:, :D]), p[1].at[x].add(d[:, D:])), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    fs = {}; p = (jnp.asarray(p0[0]), jnp.asarray(p0[1])); keys = jax.random.split(jax.random.key(4000 + seeds[0]), Q * CH); t0 = time.time(); end = min(limit or Q, Q); Ss = S_of(Q)
    with eng.patched(True, True):
        for q in range(q0, end):
            z = [pairs(P, s, q, shuffle) for s in seeds]; w, x = [np.concatenate([y[i] + j * V for j, y in enumerate(z)], 1).astype(np.int32) for i in (0, 1)]; S = int(Ss[q]) if ints else 0
            lr = 0 if ints else step * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1); p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (w, x, jnp.asarray(np.broadcast_to(lr, (CH,)), jnp.float32), keys[q * CH:(q + 1) * CH])))
            if part and ((q + 1) % 4 == 0 or q + 1 == end): t = part.with_name("tmp_" + part.name); np.savez(t, p=np.stack(p), q=q + 1); os.replace(t, part)
            if arm == "reads" and (q - q0) % 4 == 0: e = (time.time() - t0) / (q + 1 - q0); log(f"{q + 1}/{Q} S={S} {e / CH:.3f} s/update, left {e * (end - q - 1) / 60:.0f} min", flush=True)
    rw.J = 1.; e = np.stack([np.asarray(y).reshape(n, V, D) for y in p], 1)
    return e, dict(max_abs=float(abs(e).max()), arm=arm, seeds=list(seeds), K=K, step=step, D=D, V=V, J=J, shuffle=shuffle, positives=Q * CH * BATCH, batch=BATCH, warm_free=WARM.get(K), seconds=time.time() - t0, resumed_at=q0, device=str(jax.devices()[0]))

def auc(e, i, d, neg, both=True):
    """per-positive AUC - .5 of one seed; the score is the exact mean P(y_b=+1) (own/reads) or the dot product (w2v)"""
    e = jnp.asarray(e, jnp.float32) * (2. ** i["step"] if i["arm"] in ("reads", "surr") else 1); K, D = i["K"], i["D"]; f = jax.jit(lambda a, b: (a * b).sum(1) if i["arm"] == "w2v" else rw.marginals(rw.log_R(a, b, c) + rw.field_f(D // c, K), K).mean(1)); rw.field_f(D // c, K)
    h = e[0][d[:, 0]]; s = np.asarray(f(h, e[1][d[:, 1]])); u = np.zeros(len(d))
    for k in range(neg.shape[1]): t = np.asarray(f(h, e[1][neg[:, k]])); u += (s > t) + .5 * (s == t)
    return u / neg.shape[1] - .5

def name(i): return f"{i['arm']}_D{i['D']}_K{i['K']}_J{i['J']}" + "_shuf" * i["shuffle"] + f"_nb{NB}" * (NB > 1) + f"_S{S0}" * (S0 != 512) + f"_st{i['step']}_p{i['positives']}_s" + "".join(map(str, i["seeds"]))

if __name__ == "__main__":
    from pipe import Pairs, dev_set
    a = sys.argv; arm, seeds, K, step = a[1], [int(s) for s in a[2].split(",")], float(a[3]), float(a[4]); D = int(a[5]) if len(a) > 5 else 48; pos = int(float(a[6])) if len(a) > 6 else 4_800_000; J = float(a[7]) if len(a) > 7 else 1.; sh = len(a) > 8
    P = Pairs(V); i = dict(arm=arm, seeds=seeds, K=K, step=step, D=D, J=J, shuffle=sh, positives=pos // (BATCH * CH) * BATCH * CH); f = H / "runs" / (name(i) + ".npz"); assert not f.exists(), f
    e, i = train(P, arm, seeds, K, step, D, pos, J, sh, part=H / "runs" / ("part_" + f.name) if arm == "reads" else None); np.savez_compressed(f, emb=e); d, neg, _ = dev_set(V); i["dev"] = [float(auc(e[j], i, d, neg).mean()) for j in range(len(seeds))]; f.with_suffix(".json").write_text(json.dumps(i, indent=1)); print(f.stem, [round(x, 4) for x in i["dev"]], round(i["seconds"]), "s", flush=True)
