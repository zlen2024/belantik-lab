"""Track B: exact moments of the pooled rule (distill.py arm hostavg) at V = 5,000 / 10,000 / 30,168. DEV only.
python sc.py '{"V":30168,"D":96,"ppw":930,...}' ...   checkpoints every 4 chunks, resumes; one line per finished run in res.jsonl"""
import sys, json, time, hashlib; from pathlib import Path
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/B"; R = P/"experiments/w2e/sim9_v1/runs"; sys.path[:0] = [str(P/".tmp/tracks5/plan"), str(P/"experiments/w2e/sgns_distill_v1")]
import distill as d, numpy as np; from scipy.stats import spearmanr
if any("surr" in a for a in sys.argv): import sur, big; big.surr = sur.surr
T0 = time.time(); un = d.unit; z = np.load(R/"teacher_default.npz"); words = z["words"].tolist(); XF = z["X"].astype(np.float32); N = len(words); ix = {w:i for i,w in enumerate(words)}
ban = np.load(R/"banned_pairs.npy").astype(np.int64); BAN = np.unique(ban.min(1)*N+ban.max(1))
DV = []
for n in ("mturk287","simverb"):
    q = [l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; DV.append(tuple(map(np.array, zip(*[(ix[a],ix[b],float(g)) for a,b,g in q if a in ix and b in ix]))))
dw = np.unique(np.concatenate([np.r_[a,b] for a,b,_ in DV]))
def vocab(V):                                        # most frequent words + every DEV word, V in total (global ids, sorted)
    if V >= N: return np.arange(N)
    lo = 0; hi = V
    while lo < hi: m = (lo+hi+1)//2; lo, hi = (m, hi) if m+(dw>=m).sum() <= V else (lo, m-1)
    return np.union1d(np.arange(lo), dw)
CORE = vocab(5000)
def devcos(E): return [(E[a]*E[b]).sum(1) for a,b,_ in DV]                                  # E: N x D, unit rows
def score(c): return [100*spearmanr(x, t[2]).statistic for x,t in zip(c, DV)]
rk = lambda v: np.argsort(np.argsort(v))
def fid(E, g, S):
    """held-out pairs, 400 core words as queries, candidates in g (global ids): Spearman and top-10 overlap with the teacher; same queries at every V"""
    q = np.random.default_rng(3).choice(CORE, 400, replace=False); a, b = [], []
    for i in q: m = g[d.held(np.full(len(g), i), g) & (g != i)]; s, t = E[m]@E[i], S[m]@S[i]; a.append(np.corrcoef(rk(s), rk(t))[0,1]); b.append(len(set(np.argsort(-s)[:10]) & set(np.argsort(-t)[:10]))/10)
    return float(np.mean(a)), float(np.mean(b))
def full(E, g): F = np.zeros((N, E.shape[1]), np.float32); F[g] = un(E-E.mean(0)); return F
class Teach(d.Teacher):
    def __init__(s, g, cf): s.g = g; s.build(XF[g], cf); s.drop = []
    def build(s, X, cf):                             # as distill.Teacher.__init__, blocks of 500; cdf must stay float64 (at row 30,000 float32 has steps of .002)
        V = len(X); s.V, s.cf, k = V, cf, cf["k"]; X = s.X = un(X-X.mean(0)).astype(np.float32); s.ids = np.arange(V); r = np.random.default_rng(3); a, b = r.choice(s.ids, (2,200000)); c = np.concatenate([np.einsum("ij,ij->i", X[a[o:o+20000]], X[b[o:o+20000]]) for o in range(0,200000,20000)]); s.sd = float(c[a != b].std())
        s.i = np.zeros((V,k), np.int32); s.cdf = np.zeros((V,k)); tm = np.zeros(V, np.float32)
        for o in range(0, V, 500):
            C = X[o:o+500]@X.T/s.sd; C[np.arange(len(C)), np.arange(o,o+len(C))] = -99; i = np.argpartition(-C, k, 1)[:, :k]; v = np.take_along_axis(C, i, 1); s.i[o:o+500] = i; p = np.exp((v-v.max(1, keepdims=True))/cf["tau"]).astype(np.float64); s.cdf[o:o+500] = np.cumsum(p/p.sum(1, keepdims=True), 1).clip(0,1)+np.arange(o,o+len(C))[:, None]
        s.cdf = s.cdf.ravel()
    def draw(s, seed, q):                            # same random stream as distill.Teacher.draw; dot products in blocks (the original needs ~900 MB)
        cf = s.cf; r = np.random.default_rng([seed, 7, q]); n = d.G*d.CH; k = int(d.G*cf["half"]); w = r.choice(s.ids, n); x = r.choice(s.ids, n)
        nb = s.i.ravel()[np.searchsorted(s.cdf, w+r.random(n)*.999999, "right").clip(0, s.i.size-1)]; x = np.where(np.tile(np.arange(d.G) < k, d.CH), nb, x); sw = r.random(n) < .5; w, x = np.where(sw, x, w), np.where(sw, w, x)
        c = np.concatenate([np.einsum("ij,ij->i", s.X[w[o:o+20000]], s.X[x[o:o+20000]]) for o in range(0, n, 20000)]); y = np.floor(d.R/(1+np.exp(-(c/s.sd-cf["b"])/cf["s"]))+r.random(n))
        a, b = s.g[w].astype(np.int64), s.g[x].astype(np.int64); bn = np.isin(np.minimum(a,b)*N+np.maximum(a,b), BAN); s.drop.append(float(bn.mean())); m = (w != x) & ~d.held(a, b) & (~bn | bool(cf.get("noban", 0)))
        return [v.reshape(d.CH, d.G) for v in (w.astype(np.int32), x.astype(np.int32), y.astype(np.int32), m)]
def refs():
    v4 = np.load(R/"src.npz")["v4"].astype(np.float32); al = np.arange(N); S = full(XF, al)
    for n,E in (("v4 cosine", un(v4)), ("v4 centred", full(v4, al)), ("teacher", S)): c = devcos(E); s = score(c); print(n, "V", N, np.round(s,1), "mean %.2f" % np.mean(s), flush=True); np.save(O/("dc_"+n.replace(" ","_")+".npy"), np.concatenate(c))
    for V in (5000,10000,N):
        g = vocab(V); X = un(XF[g]-XF[g].mean(0)); X = X-X.mean(0); e,v = np.linalg.eigh(X.T@X); v = v[:, ::-1]; print("V", len(g), "frequent", int((np.diff(g)==1).argmin())+1, "teacher", np.round(score(devcos(full(XF[g],g))),1))
        for D in (48,96): E = full(X@v[:,:D], g); s = score(devcos(E)); print(f"  PCA-{D}", np.round(s,1), "mean %.2f" % np.mean(s), "fid core rho %.3f r10 %.3f | all rho %.3f r10 %.3f" % (*fid(E,CORE,S), *fid(E,g,S)), flush=True)
    print("DEV pairs", [len(t[0]) for t in DV], "DEV words", len(dw))
def peak():
    import ctypes as C; b = (C.c_size_t*10)(); b[0] = 72; k = C.windll.kernel32; k.GetCurrentProcess.restype = C.c_void_p; k.K32GetProcessMemoryInfo(C.c_void_p(k.GetCurrentProcess()), C.byref(b), 72); return b[1]/1e6      # PeakWorkingSetSize
def run(cf0, budget):
    cf = dict(d.DEF, arm="hostavg", tau=2, lr=.4, ppw=930, V=N, D=96); cf.update(cf0); g = vocab(cf["V"]); cf["V"] = len(g); cf["pairs"] = cf["ppw"]*len(g); name = hashlib.md5(json.dumps(cf, sort_keys=True).encode()).hexdigest()[:10]; part = O/f"part_{name}.npz"; done = O/"res.jsonl"
    if done.exists() and any(json.loads(l)["id"] == name for l in done.read_text().splitlines()): print("have", cf0); return True
    Q = int(cf["pairs"])//(d.G*d.CH); T = Teach(g, cf); q = int(np.load(part)["q"]) if part.exists() else 0; t = time.time(); step = 4
    while q < Q:
        t1 = time.time(); lim = min(Q, q+step); p,i = d.train(T, cf, part=part, limit=lim); sp = (time.time()-t1)/(lim-q); q = lim; left = budget-(time.time()-T0); step = int(left*.8/sp)//4*4
        if q < Q and step < 4: print(f"paused {cf0} at {q}/{Q}, {sp:.2f} s/chunk", flush=True); return False
    if q == Q and "p" not in locals(): p,i = d.train(T, cf, part=part)
    E = full(d.fields(p, cf), g); S = full(XF, np.arange(N)); c = devcos(E); s = score(c); a, b = fid(E,CORE,S), fid(E,g,S); mx = float(abs(d.fields(p,cf)).max())
    o = dict(id=name, cf=cf, mturk=s[0], simverb=s[1], mean=float(np.mean(s)), core_rho=a[0], core_r10=a[1], all_rho=b[0], all_r10=b[1], max=mx, sec=round(time.time()-t), ban=float(np.mean(T.drop)) if T.drop else None)
    np.save(O/f"dc_{name}.npy", np.concatenate(c)); open(done,"a").write(json.dumps(o)+"\n"); part.exists() and part.unlink()
    print(json.dumps(cf0), f"Q{Q} | mturk {s[0]:.1f} simverb {s[1]:.1f} mean {o['mean']:.2f} | core rho {a[0]:.3f} r10 {a[1]:.3f} | all rho {b[0]:.3f} r10 {b[1]:.3f} | max {mx:.2f} {o['sec']}s ban {o['ban']} peakMB {peak():.0f}", flush=True); return True
if __name__ == "__main__":
    if sys.argv[1] == "refs": refs(); sys.exit()
    for j in sys.argv[1:]:
        if time.time()-T0 > 225: print("not run", j); continue
        c = json.loads(j); [run(x, 262) for x in (c if isinstance(c, list) else [c])]
