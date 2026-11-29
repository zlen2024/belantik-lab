"""Pindaan 32 / Z1G (spec frozen in commit e229819): auxiliary-gadget IB2 (k<=2) on the published Z1 topology.

Gadget: each leaf-leaf edge J -> auxiliary t with couplings a to x and sign(J)*a to y, a = 1/2 arcosh(exp(2|J|)).
Colours: {h, all t} and {all leaves}. Placement certificate on Z1 offsets (1,0),(2,1),(2,3),(4,1) and rotations.
Exact: auxiliaries marginalised analytically, all 2^(1+6k) logical states enumerated, vs the original R5 mapping.
Sampling: THRML 2-colour block Gibbs on the gadget vs the 7-block original (R5 schedule).
"""
from itertools import combinations
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R

RULES = [(1, 0), (2, 1), (2, 3), (4, 1)]; TOY_WINDOWS = (0, 1, 2); GRID_WINDOWS = (0, 12, 38); TOL = 1e-10


def offsets():
    off = set()
    for a, b in RULES:
        off |= {(a, b), (-b, a), (-a, -b), (b, -a)}
    return sorted(off)


OFF = offsets()


def nb(p):
    return [(p[0] + dx, p[1] + dy) for dx, dy in OFF]


# ---------------------------------------------------------------- gadget graph

def gadget(b, edges, J, k):
    """Return (b_g, edges_g, J_g, aux_of) with aux spins appended after the 1+6k logical spins."""
    n = 1 + 6*k; bg = list(b); eg, Jg, aux_of = [], [], {}
    for (x, y), j in zip(edges, J):
        if x == 0:
            eg.append((x, y)); Jg.append(j); continue
        a = .5*math.acosh(math.exp(2*abs(j))); t = len(bg); bg.append(0.); aux_of[(x, y)] = t
        eg += [(x, t), (t, y)]; Jg += [a, math.copysign(a, j) if j != 0 else 0.]
    return np.array(bg), eg, np.array(Jg), aux_of


def logical_logweights(b, edges, J, k, use_gadget):
    """log weight of every logical state (2^(1+6k)); gadget aux marginalised analytically (constants dropped)."""
    n = 1 + 6*k; S = (2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1).astype(float); lw = S@b
    for (x, y), j in zip(edges, J):
        if x == 0 or not use_gadget:
            lw += j*S[:, x]*S[:, y]
        else:
            a = .5*math.acosh(math.exp(2*abs(j))); bb = math.copysign(a, j) if j != 0 else 0.
            lw += np.logaddexp(a*S[:, x] + bb*S[:, y], -(a*S[:, x] + bb*S[:, y]))
    return S, lw


def exact_compare(b, edges, J, k):
    S, l0 = logical_logweights(b, edges, J, k, False); _, l1 = logical_logweights(b, edges, J, k, True)
    p0 = np.exp(l0 - l0.max()); p0 /= p0.sum(); p1 = np.exp(l1 - l1.max()); p1 /= p1.sum()
    return {'tv_joint': float(.5*np.abs(p0 - p1).sum()), 'p_h_orig': float(p0[S[:, 0] > 0].sum()), 'p_h_gadget': float(p1[S[:, 0] > 0].sum())}


# ---------------------------------------------------------------- placement certificate

def match(pairs, used):
    cand = [[s for s in sorted(set(nb(u)) & set(nb(v))) if s not in used] for u, v in pairs]; owner = {}
    def aug(i, seen):
        for s in cand[i]:
            if s in seen:
                continue
            seen.add(s)
            if s not in owner or aug(owner[s], seen):
                owner[s] = i; return True
        return False
    return all(aug(i, set()) for i in range(len(pairs))), owner


def place(k):
    """Deterministic search: h at (0,0); leaves chosen among h's neighbours (lexicographic); aux = distinct common neighbours."""
    h = (0, 0); N = sorted(nb(h))
    for leaves in combinations(N, 6*k):
        cues = [leaves] if k == 1 else None
        parts = [(leaves[:0] + c1, tuple(x for x in leaves if x not in c1)) for c1 in combinations(leaves, 6) if c1[0] == leaves[0]] if k == 2 else [(leaves,)]
        for part in parts:
            pairs = [p for cue in part for p in combinations(cue, 2)]
            ok, owner = match(pairs, {h, *leaves})
            if ok:
                aux = {pairs[i]: s for s, i in owner.items()}
                return {'h': h, 'cues': [list(c) for c in part], 'aux': aux}
    return None


def certificate(pl, k):
    """Check every gadget edge is a Z1 offset, all sites distinct, colours match site parity; count extra physical edges."""
    sites = [pl['h']] + [s for c in pl['cues'] for s in c] + list(pl['aux'].values())
    distinct = len(sites) == len(set(sites)); offs = set(OFF); bad = 0; logical = set()
    for c in pl['cues']:
        for s in c:
            logical.add(frozenset((pl['h'], s))); bad += ((s[0] - pl['h'][0], s[1] - pl['h'][1]) not in offs)
    for (u, v), t in pl['aux'].items():
        for s in (u, v):
            logical.add(frozenset((s, t))); bad += ((s[0] - t[0], s[1] - t[1]) not in offs)
    par = lambda s: (s[0] + s[1]) % 2; colour_ok = par(pl['h']) == 0 and all(par(t) == 0 for t in pl['aux'].values()) and all(par(s) == 1 for c in pl['cues'] for s in c)
    phys = {frozenset((u, v)) for u in sites for v in sites if u < v and (v[0] - u[0], v[1] - u[1]) in offs}
    return {'n_sites': len(sites), 'distinct': distinct, 'bad_offset_edges': bad, 'colour_parity_ok': colour_ok, 'n_logical_edges': len(logical),
            'n_extra_physical_edges_to_zero': len(phys - logical), 'ok': distinct and bad == 0 and colour_ok and len(logical) == 6*k + 30*k}


# ---------------------------------------------------------------- sampling

def sample_graph(b, edges, J, blocks_idx, key, sched=(R.N_WARM, R.N_SAMP, R.STEPS)):
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    nodes = [SpinNode() for _ in range(len(b))]
    model = IsingEBM(nodes, [(nodes[i], nodes[j]) for i, j in edges], jnp.asarray(b), jnp.asarray(J), jnp.array(1.0))
    blocks = [Block([nodes[i] for i in blk]) for blk in blocks_idx]; prog = IsingSamplingProgram(model, blocks, [])
    s = SamplingSchedule(n_warmup=sched[0], n_samples=sched[1], steps_per_sample=sched[2]); ki, kr = jax.random.split(key)
    run = jax.jit(jax.vmap(lambda i, kk: sample_states(kk, prog, s, i, [], [Block([nodes[0]])])))
    out = run(hinton_init(ki, model, blocks, (R.C,)), jax.random.split(kr, R.C))[0]
    return np.asarray(out[..., 0]).astype(np.float64)


def gadget_blocks(k, n_aux):
    n = 1 + 6*k; return [[0] + list(range(n, n + n_aux)), list(range(1, n))]


def run_job(b, edges, J, k, kind, seed):
    jax, _, _ = R._imports(); t0 = time.perf_counter(); b = np.asarray(b); J = np.asarray(J); edges = [tuple(e) for e in edges]
    key = jax.random.fold_in(jax.random.key(32), seed)
    if kind == 'gadget':
        bg, eg, Jg, aux = gadget(b, edges, J, k); x = sample_graph(bg, eg, Jg, gadget_blocks(k, len(aux)), key)
    else:
        x = R.sample_h(b, edges, J, key)
    st = R.chain_stats(x); st['degenerate'] = bool(x.var() == 0)
    return {'kind': kind, 'seed': seed, **st, 'chain_means': x.mean(1).tolist(), 'seconds': time.perf_counter() - t0}


def windows():
    """The 6 frozen windows as (id, params, center, cues); all must have k = 2."""
    from scripts import run_r5c as X
    p, wins = R.toy(); out = [(f'toy{i}', p, wins[i][0], list(wins[i][1])) for i in TOY_WINDOWS]
    grid, ck = X.build_grid()
    out += [(f"grid{gi}:{grid[gi]['gid']}", ck[grid[gi]['ckpt']]['params'], grid[gi]['center'], list(grid[gi]['cues'])) for gi in GRID_WINDOWS]
    if any(len(c) != 2 for *_, c in out):
        raise SystemExit('frozen windows must all have k = 2')
    return out


def p_h(b, e, J, k):
    S, lw = logical_logweights(b, e, J, k, True); w = np.exp(lw - lw.max()); return float(w[S[:, 0] > 0].sum()/w.sum())


def exact_window(p, w, cues):
    """Z1G.1 (2): gadget (aux marginalised) vs original mapping and vs the IB2 oracle; O2 via gadget P(h | other cues) x emission."""
    f, P, sc, logZ = R.classical(p); k = len(cues); b, e, J = R.mapping(p, logZ, w, cues)
    cmp = exact_compare(b, e, J, k); oracle = R.exact_posterior(f, P, w, cues); ho = R.exact_heldout(f, P, w, cues); o2 = []
    for j in range(k):
        others = cues[:j] + cues[j + 1:]; bj, ej, Jj = R.mapping(p, logZ, w, others); r = p_h(bj, ej, Jj, len(others)); em = R.emission(sc, logZ, w, cues[j])
        o2.append(abs(r*em[0] + (1 - r)*em[1] - ho[j]))
    bg, eg, Jg, aux = gadget(b, e, J, k)
    out = {**cmp, 'oracle': oracle, 'abs_p_h_gadget_minus_oracle': abs(cmp['p_h_gadget'] - oracle), 'o2_max_abs': float(max(o2)),
           'max_abs_aux_coupling': float(max(abs(Jg[i]) for i, (u, v) in enumerate(eg) if u >= 1 + 6*k or v >= 1 + 6*k)),
           'max_abs_bias': float(np.abs(bg).max()), 'max_abs_logical_J': float(np.abs(J).max()), 'n_spins': len(bg), 'n_edges': len(eg)}
    out['ok'] = out['tv_joint'] <= TOL and out['abs_p_h_gadget_minus_oracle'] <= TOL and out['o2_max_abs'] <= TOL
    return out, (b, e, J)


def decide_rule(cert_ok, exact_ok, gadget_rows):
    if not cert_ok:
        return 'gadget_not_placeable'
    if not exact_ok:
        return 'gadget_not_exact'
    conv = [r for r in gadget_rows if (not r['degenerate']) and r['rhat'] <= 1.05 and r['ess'] >= 400]
    if any(abs(r['z']) > 4 for r in conv):
        return 'gadget_sampling_mismatch'
    if len(conv) == len(gadget_rows) and gadget_rows:
        return 'gadget_exact_and_mixes'
    return 'gadget_exact_mixing_limited'
