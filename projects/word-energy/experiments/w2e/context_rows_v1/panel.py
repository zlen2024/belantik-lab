"""Pseudo-word panel. One pseudo-word = two unrelated words (side 0, side 1) merged into one token.
  python panel.py dev                      builds DEV: training occurrences (old articles) + scoring occurrences (reserved articles, DEV share)
  python panel.py count                    TEST: number of eligible words from vocabulary counts only; opens no text
  python panel.py test --frozen <commit>   TEST build. DO NOT RUN before the protocol is frozen. Refuses without a commit and refuses twice.
Article split: TRAIN list rank >= 12,000; sha256('context-panel-v1:' + title) mod 100 < 25 -> DEV, else TEST. Word split: the same hash with 'word:' ; words of the plan's probe pairs can never be TEST words."""
import array, hashlib, json, sys, time; from pathlib import Path; import numpy as np
P = Path(__file__).resolve().parents[3]; S = P / "experiments/w2e/sgns_vocab5k_v1"; W = P / "experiments/w2e"; OUT = Path(__file__).resolve().parent / "runs"; sys.path[:0] = [str(S), str(P)]
V, OOV, EOR, WIN = 5000, 65535, 65534, 8                                     # OOV also marks a hidden original word
NP = dict(dev=100, test=300); CAP, NOCC, MINOCC, MINCTX, LO, HI = 2000, 16, 8, 4, 300, 3000
sha = lambda x: hashlib.sha256(("context-panel-v1:" + x).encode()).hexdigest(); b100 = lambda x: int(sha(x)[:12], 16) % 100
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def rows(names):                                                              # same as sgns_distill_v1/distill.py rows()
    z = np.load(W / "sgns_distill_v1/runs/teacher.npz"); n = names.split("+"); ok = np.all([z[a + "_ok"][:V] for a in n], 0); X = [unit(z[a][:V].astype(np.float32)) for a in n]; X = np.concatenate([unit(x - x[ok].mean(0)) for x in X], 1); return unit(X - X[ok].mean(0)) * ok[:, None], ok
z = np.load(S / "runs/data/vocab.npz"); words = z["words"]; cnt = z["count"]; X, _ = rows("gnews"); X3, ok = rows("gnews+v3"); idf = np.log(cnt.sum() / cnt[:V])
C = X @ X.T; C[:, ~ok] = -9; np.fill_diagonal(C, -9); NN30 = np.argsort(-C, 1)[:, :30]
def probe_words():                                                            # the pairs of plan/probe3.py, rebuilt with its own rule and seed
    T = np.fromfile(S / "runs/data/tok_dev.bin", np.uint16).astype(int); r = np.random.default_rng(0); nn = np.argsort(-(X3 @ X3.T), 1)[:, 1:11]; cN = np.bincount(T[T < V], minlength=V); cand = [i for i in range(300, 3000) if ok[i] and len(words[i]) > 3 and cN[i] >= 8]; r.shuffle(cand); u = []; n = 0
    while len(cand) > 1 and n < 150:
        a = cand.pop(); j = next((k for k in range(len(cand) - 1, -1, -1) if X3[a] @ X3[cand[k]] < .05 and not set(nn[a]) & set(nn[cand[k]])), None)
        if j is not None: u += [a, cand.pop(j)]; n += 1
    return set(u)
def eligible(part):
    pw = probe_words(); e = [i for i in range(LO, HI) if ok[i] and len(words[i]) > 3]; d = [i for i in e if b100("word:" + str(words[i])) < 25]; t = [i for i in e if b100("word:" + str(words[i])) >= 25]
    return d if part == "dev" else [i for i in t if i not in pw]
def choose(part):
    """half balanced (major share <= .55), half skewed (.70-.90) by natural count in the 12,000 training articles"""
    pool, ban, n = eligible(part), set(), NP[part]
    for _ in range(50):
        r = np.random.default_rng([20261226, part == "test"]); q = [i for i in pool if i not in ban]; r.shuffle(q); free = set(q); pairs = []
        for lo, hi in ((.70, .90), (.50, .55)):                               # skewed first: harder to fill
            m = 0
            for a in q:
                if m == n // 2: break
                if a not in free: continue
                for b in q:
                    if b == a or b not in free: continue
                    s = max(cnt[a], cnt[b]) / (cnt[a] + cnt[b])
                    if lo <= s <= hi and C[a, b] < .05 and not set(NN30[a]) & set(NN30[b]) and b not in NN30[a] and a not in NN30[b]: pairs.append((a, b)); free -= {a, b}; m += 1; break
        o = {x for p in pairs for x in p}; bad = {x for x in o if sum(y not in o for y in NN30[x]) < 10}
        if len(pairs) < n: raise SystemExit(f"only {len(pairs)} pairs")
        if not bad: break
        ban |= bad
    else: raise SystemExit("no stable set")
    pairs = [pairs[i] for i in r.permutation(n)]; return np.array([p if r.random() < .5 else p[::-1] for p in pairs]), o
def windows(T, pos, hide):
    """8 tokens each side, cut at the row end, every original word of the panel hidden (OOV)"""
    off = np.r_[-WIN:0, 1:WIN + 1]; i = pos[:, None] + off; w = np.where((i >= 0) & (i < len(T)), T[i.clip(0, len(T) - 1)], EOR); e = w == EOR
    L = np.maximum.accumulate(e[:, WIN - 1::-1], 1)[:, ::-1]; R = np.maximum.accumulate(e[:, WIN:], 1); w[np.c_[L, R]] = EOR; h = hide[w]; w[h] = OOV; return w.astype(np.uint16), h.sum(1)
use_ = np.zeros(65536, bool); use_[100:V] = ok[100:]                          # usable context word: rank 100-4,999 with a teacher row
def reserved(part):
    """token stream of the reserved articles of this part only; other articles are skipped before tokenising"""
    from titles import FILES, articles; from scripts.build_wikitext2_document_data import TOK
    J = json.loads((S / "runs/data/split.json").read_text()); tr = J["train"]; R = tr[12_000:]; assert not set(R) & (set(tr[:12_000]) | set(J["dev"]) | set(J["test"]) | set(J["skip_old"]))
    want = {t for t in R if (b100(t) < 25) == (part == "dev")}; rk = {w: i for i, w in enumerate(words.tolist())}; a, art, seen = array.array("H"), [], []; t0 = time.time()
    for f in FILES:
        for t, rs in articles(f):
            if t not in want or len(rs) < 5: continue
            art.append(len(a)); seen.append(t)
            for x in rs: a.extend([rk.get(w, OOV) for w in TOK.findall(x.lower())]); a.append(EOR)
        print(f.name, len(seen), len(a), f"{time.time() - t0:.0f}s", flush=True)
    return np.frombuffer(a, np.uint16), np.array(art), seen, len(want)
def build(part):
    t0 = time.time(); pr, o = choose(part); N = len(pr); r = np.random.default_rng([5, part == "test"]); hide = np.zeros(65536, bool); hide[list(o)] = True; hide[[OOV, EOR]] = False
    pid = np.full(65536, -1); side = np.zeros(65536, int)
    for k, (a, b) in enumerate(pr): pid[[a, b]] = k; side[b] = 1
    NNc = {int(x): np.array([y for y in NN30[x] if y not in o][:10]) for x in o}
    # training occurrences: natural mixture, at most CAP per pseudo-word
    T = np.fromfile(S / "runs/data/tok_train.bin", np.uint16); st = np.load(S / "runs/data/art_train.npy"); pos = np.flatnonzero(hide[T]); w, _ = windows(T, pos, hide); g = use_[w].sum(1) >= MINCTX; pos, w = pos[g], w[g]; c = T[pos]; k = pid[c]
    perm = r.permutation(len(pos)); keep = np.sort(np.concatenate([perm[k[perm] == j][:CAP] for j in range(N)])); keep = keep[r.permutation(len(keep))]; pos, w, c, k = pos[keep], w[keep], c[keep], k[keep]
    np.savez_compressed(OUT / f"{part}_train_x.npz", pair=k.astype(np.int16), ctx=w); np.savez_compressed(OUT / f"{part}_train_key_SCORE_ONLY.npz", side=side[c].astype(np.int8), pos=pos, art=np.searchsorted(st, pos, "right") - 1)
    ntr = np.stack([np.bincount(k[side[c] == s], minlength=N) for s in (0, 1)], 1); hw = {x.tobytes() for x in w}; del T; print("train rows", len(k), f"{time.time() - t0:.0f}s", flush=True)
    # scoring occurrences
    T, art, seen, nw = reserved(part); pos = np.flatnonzero(hide[T]); w, nh = windows(T, pos, hide); c = T[pos]; A = np.searchsorted(art, pos, "right") - 1; av = np.bincount(c, minlength=65536); g = use_[w].sum(1) >= MINCTX
    g &= np.array([x.tobytes() not in hw for x in w]); R = {}; near_top = {int(x): set(NN30[x].tolist()) for x in o}
    for x in sorted(o):
        k = pid[x]; ab = near_top[int(pr[k][0])] | near_top[int(pr[k][1])]; got = []; pa = {}; sw = set()
        for i in r.permutation(np.flatnonzero(g & (c == x))):
            if len(got) == NOCC: break
            if pa.get(A[i], 0) == 2 or w[i].tobytes() in sw: continue        # at most two per article; no repeated window
            u = np.unique(w[i][use_[w[i]]]); u = u[np.argsort(-idf[u])]
            for m in (3, 5, 8):                                              # ten neighbours of the rarest context words
                n = np.setdiff1d(NN30[u[:m], :10].ravel(), np.r_[u, list(ab), list(o)])
                if len(n) >= 10: break
            if len(n) < 10: continue
            pa[A[i]] = pa.get(A[i], 0) + 1; sw.add(w[i].tobytes()); got.append((i, r.permutation(n)[:10]))
        R[int(x)] = got
    E = []
    for k, (a, b) in enumerate(pr):
        n = min(len(R[int(a)]), len(R[int(b)])); n = n if n >= MINOCC else 0
        for s, x, y in ((0, a, b), (1, b, a)): E += [(k, s, i, NNc[int(x)], NNc[int(y)], q) for i, q in R[int(x)][:n]]
    E = [E[i] for i in r.permutation(len(E))]; i = np.array([e[2] for e in E]); k = np.array([e[0] for e in E]); s = np.array([e[1] for e in E])
    np.savez_compressed(OUT / f"{part}_eval_x.npz", pair=k.astype(np.int16), ctx=w[i])
    cand = np.stack([np.r_[e[3], e[4], e[5]] for e in E]).astype(np.uint16)  # columns 0-9 true sense, 10-19 other sense, 20-29 context only
    np.savez_compressed(OUT / f"{part}_eval_key_SCORE_ONLY.npz", side=s.astype(np.int8), cand=cand, orig=np.stack([pr[k, s], pr[k, 1 - s]], 1).astype(np.uint16), pos=pos[i], art=A[i], in_window=(cand[:, :, None] == w[i][:, None]).any(2), hidden=nh[i])
    nev = np.array([[(k[s == q] == j).sum() for q in (0, 1)] for j in range(N)]); PJ = [dict(pair=j, words=[str(words[a]), str(words[b])], rank=[int(a), int(b)], count_all=[int(cnt[a]), int(cnt[b])], major_share_natural=round(float(max(cnt[a], cnt[b]) / (cnt[a] + cnt[b])), 3), n_train=ntr[j].tolist(), major_share_train=round(float(ntr[j].max() / ntr[j].sum()), 3), kind="balanced" if max(cnt[a], cnt[b]) / (cnt[a] + cnt[b]) <= .55 else "skewed", available_eval=[int(av[a]), int(av[b])], n_eval=nev[j].tolist(), cos_teacher=round(float(C[a, b]), 3)) for j, (a, b) in enumerate(pr)]
    (OUT / f"{part}_pairs_SCORE_ONLY.json").write_text(json.dumps(PJ, indent=0)); fs = [OUT / f"{part}_{q}" for q in ("train_x.npz", "train_key_SCORE_ONLY.npz", "eval_x.npz", "eval_key_SCORE_ONLY.npz", "pairs_SCORE_ONLY.json")]
    m = dict(part=part, pairs=N, pairs_scored=int((nev.min(1) >= MINOCC).sum()), eval_rows=len(E), train_rows=int(ntr.sum()), reserved_articles=len(seen), reserved_titles=nw, reserved_tokens=int((T != EOR).sum()), title_sha=hashlib.sha256("\n".join(sorted(set(seen))).encode()).hexdigest(), code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             settings=dict(V=V, window=WIN, cap=CAP, per_sense=NOCC, min_occ=MINOCC, min_context=MINCTX, ranks=[LO, HI]), files={f.name: dict(bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in fs})
    (OUT / f"manifest_{part}.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m, indent=1), f"{time.time() - t0:.0f}s")
if __name__ == "__main__":
    a = sys.argv[1]
    if a == "count": e = eligible("test"); print(dict(test_words_eligible=len(e), needed=600, dev_words_eligible=len(eligible("dev")), min_count=int(cnt[e].min()), max_count=int(cnt[e].max())))
    elif a == "dev": build("dev")
    elif a == "test":
        if len(sys.argv) < 4 or sys.argv[2] != "--frozen": raise SystemExit("TEST stays closed: freeze the protocol first, then pass --frozen <commit>")
        L = OUT / "test_built.lock"; L.open("x").write(sys.argv[3]); build("test")
