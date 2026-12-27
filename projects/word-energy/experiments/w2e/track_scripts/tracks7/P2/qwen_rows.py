"""Qwen2-VL-2B text part, numpy, one layer at a time, resumable. python qwen_rows.py {test|dev|all}
Hidden state at the last sub-token of X in 'The meaning of the word X'."""
import sys, json, time; from pathlib import Path; import numpy as np; t0 = time.time()
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P / ".tmp/tracks7/P2"; mode = sys.argv[1]
D = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c"
wm = json.loads((D / "model.safetensors.index.json").read_text())["weight_map"]; hdr = {}
for f in set(wm.values()):
    with open(D / f, "rb") as h: n = int.from_bytes(h.read(8), "little"); hdr[f] = (8 + n, json.loads(h.read(n)))
def raw(k): f = wm[k]; o, h = hdr[f]; h = h[k]; assert h["dtype"] == "BF16"; return np.memmap(D / f, np.uint16, "r", o + h["data_offsets"][0], tuple(h["shape"]))
f32 = lambda a: (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
vb = json.loads((D / "vocab.json").read_text(encoding="utf8")); mg = {tuple(l.split(" ")): i for i, l in enumerate((D / "merges.txt").read_text(encoding="utf8").rstrip("\n").split("\n"))}
def bpe(w):                                    # one ascii word with its leading-space mark
    s = list(w)
    while len(s) > 1:
        r, i = min((mg.get((s[i], s[i + 1]), 1 << 30), i) for i in range(len(s) - 1))
        if r == 1 << 30: break
        s[i:i + 2] = [s[i] + s[i + 1]]
    return [vb[x] for x in s]
G = "\u0120"; enc = lambda t: [i for j, w in enumerate(t.split(" ")) for i in bpe((G if j else "") + w)]
C, H, KV, L = 1536, 12, 2, 28; hd = C // H; inv = 1e6 ** (-np.arange(0, hd, 2) / hd)
def rot(x, pos):                               # x (B,h,T,hd)
    a = np.outer(pos, inv); a = np.concatenate([a, a], 1).astype(np.float32); return x * np.cos(a) + np.concatenate([-x[..., hd // 2:], x[..., :hd // 2]], -1) * np.sin(a)
mm = lambda x, W: (x.reshape(-1, x.shape[-1]) @ W.T).reshape(x.shape[:-1] + (W.shape[0],))   # one big matmul, not one per word
rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g
class Layer:
    def __init__(s, l):
        p = f"model.layers.{l}."; s.w = {k[len(p):].replace(".weight", ""): f32(raw(k)) for k in wm if k.startswith(p)}
    def __call__(s, x, past=None):             # x (B,T,C) -> x, (k,v)
        w = s.w; B, T, _ = x.shape; y = rms(x, w["input_layernorm"]); o = 0 if past is None else past[0].shape[2]; pos = np.arange(o, o + T)
        pr = lambda n, h: (mm(y, w[f"self_attn.{n}_proj"]) + w[f"self_attn.{n}_proj.bias"]).reshape(B, T, h, hd).transpose(0, 2, 1, 3)
        q, k, v = rot(pr("q", H), pos), rot(pr("k", KV), pos), pr("v", KV); own = (k, v)
        if past is not None: k, v = [np.concatenate([np.broadcast_to(a, (B,) + a.shape[1:]), b], 2) for a, b in zip(past, (k, v))]
        k, v = np.repeat(k, H // KV, 1), np.repeat(v, H // KV, 1); a = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd).astype(np.float32)
        a = np.where(np.arange(o + T)[None] > pos[:, None], -np.inf, a).astype(np.float32); a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        x = x + mm((a @ v).transpose(0, 2, 1, 3).reshape(B, T, C), w["self_attn.o_proj"]); y = rms(x, w["post_attention_layernorm"]); g = mm(y, w["mlp.gate_proj"])
        return x + mm((g / (1 + np.exp(-np.clip(g, -60, 60)))) * mm(y, w["mlp.up_proj"]), w["mlp.down_proj"]), own
E_ = raw("model.embed_tokens.weight"); PRE = enc("The meaning of the word")
if mode == "test":                              # known-answer checks: next word, and cached path = plain path
    T = [enc("The capital of France is"), enc("The opposite of hot is"), PRE + bpe(G + "episcopal")]; X = [f32(E_[t])[None] for t in T]; c = f32(E_[PRE])[None]; s = f32(E_[bpe(G + "episcopal")])[None]
    for l in range(L):
        m = Layer(l); X = [m(x)[0] for x in X]; c, kv = m(c); s, _ = m(s, kv)
    inv_ = {i: w for w, i in vb.items()}; g = f32(raw("model.norm.weight")); n = E_.shape[0]
    for x, t in zip(X[:2], ("France", "hot")):
        h = rms(x[0, -1], g); z = np.concatenate([f32(E_[a:a + 16000]) @ h for a in range(0, n, 16000)]); print(t, "->", [(inv_.get(int(i), "?"), round(float(z[i]), 1)) for i in np.argsort(-z)[:5]])
    print("cached vs plain, max rel diff", float(np.abs(s[0] - X[2][0, len(PRE):]).max() / np.abs(s).max()), "tokens", T[2], f"{time.time() - t0:.0f}s"); sys.exit()
words = np.load(P / "experiments/w2e/sim9_v1/runs/src.npz")["words"].tolist()
if mode == "dev":
    d = {x for n in ("mturk287", "simverb") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines() for x in l.split("\t")[:2]}; words = [w for w in words if w in d]
ids = [bpe(G + w) for w in words]; n = np.array(list(map(len, ids))); off = np.r_[0, np.cumsum(n)]; flat = np.array([i for t in ids for i in t]); W = O / f"st_{mode}"; W.mkdir(exist_ok=True)
done = sorted(int(p.stem[1:]) for p in W.glob("s*.npz"))
if done: l0 = done[-1]; z = np.load(W / f"s{l0:02d}.npz"); X, c = z["X"], z["c"]; z.close()
else: l0, X, c = 0, f32(E_[flat]), f32(E_[PRE])[None]
print(mode, len(words), "words", len(flat), "tokens, single-token share", (n == 1).mean().round(3), "start layer", l0, flush=True)
for l in range(l0, 21):
    t1 = time.time(); m = Layer(l); c, kv = m(c)
    for k in np.unique(n):
        I = np.flatnonzero(n == k)
        for a in range(0, len(I), 256): J = off[I[a:a + 256]][:, None] + np.arange(k); X[J] = m(X[J], kv)[0]
    if l + 1 in (7, 14, 21): r = X[off[1:] - 1]; assert np.isfinite(r).all() and np.abs(r).max() < 6e4; np.savez(O / f"q_{mode}_{l + 1}.npz", words=np.array(words), X=r.astype(np.float16))
    np.savez(W / "tmp.npz", X=X, c=c); (W / "tmp.npz").replace(W / f"s{l + 1:02d}.npz"); (W / f"s{l:02d}.npz").unlink(missing_ok=True); dt = time.time() - t1
    print(f"layer {l + 1} {dt:.0f}s |X| {np.linalg.norm(X, axis=1).mean():.0f} max {np.abs(X).max():.0f} total {time.time() - t0:.0f}s", flush=True)
    if time.time() - t0 + 1.4 * dt > 285: print("PAUSE", flush=True); break
else: print("DONE")
