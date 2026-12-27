"""3-D energy landscape drawn from real model energies. The surface is a local soft minimum over nearby words (same idea as energy_landscape.html); marked words are exact energies."""
import json, sys; from pathlib import Path; import numpy as np; from PIL import Image, ImageDraw
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parent / "hf_release/word2energy"))
G, BW, BT, BASE = 72, .042, 4.0, .42; MAP = np.load(R.parent / "visual_landscape/map.npy"); MAP = MAP - (MAP.max(0) + MAP.min(0)) / 2; MAP = MAP / abs(MAP).max(); CFG = json.loads((R.parent / "hf_release/word2energy/config.json").read_text()); WORDS = json.loads((R.parent / "hf_release/word2energy/vocab.json").read_text()); ID = {w: i for i, w in enumerate(WORDS)}
ax = np.linspace(-1, 1, G); gx, gy = np.meshgrid(ax, ax); _d = (gx.ravel()[:, None] - MAP[None, :, 0]) ** 2 + (gy.ravel()[:, None] - MAP[None, :, 1]) ** 2; WT = np.exp(-_d / (2 * BW * BW)); WT[WT < 1e-3] = 0; WS = WT.sum(1); SEEN = (WS.reshape(G, G) > .6); SEEN = SEEN[1:, 1:] & SEEN[:-1, :-1] & SEEN[1:, :-1] & SEEN[:-1, 1:]


def logZ(u):
    K = CFG["K"]; a = np.zeros(u.shape[:-1]); b = u[..., 0]
    for i in range(1, u.shape[-1]): a, b = np.logaddexp(a + K, b - K), np.logaddexp(a - K, b + K) + u[..., i]
    return np.logaddexp(a, b)


def energies(h, g):
    """Energy of every word (context fields g) in the landscape of one word (fields h)."""
    f = CFG["offset"]; u = np.log1p(np.tanh(CFG["J"]) * np.tanh(h) * np.tanh(g)).reshape(len(g), 16, 3).sum(-1) + f; return logZ(np.full(16, f)) - logZ(u)


def surface(e): return (-np.log((WT @ np.exp(-BT * e) + .02 * np.exp(-BT * BASE)) / (WS + .02)) / BT).reshape(G, G)
def height(Z, x, y):
    u, v = (np.clip((np.array([x, y]) + 1) / 2, 0, .9999) * (G - 1)); i, j = int(v), int(u); a, b = v - i, u - j; return (Z[i, j] * (1 - a) + Z[i + 1, j] * a) * (1 - b) + (Z[i, j + 1] * (1 - a) + Z[i + 1, j + 1] * a) * b


class View:
    def __init__(s, yaw=.6, pitch=.62, scale=3.7, cx=0., cy=-.1, zs=.42): s.yaw, s.pitch, s.scale, s.cx, s.cy, s.zs = yaw, pitch, scale, cx, cy, zs
    def proj(s, x, y, z):
        c, d = np.cos(s.yaw), np.sin(s.yaw); X, Y = c * x - d * y, d * x + c * y; return s.cx + s.scale * X, s.cy + s.scale * (Y * np.sin(s.pitch) + z * s.zs * np.cos(s.pitch)), Y


STOPS = np.array([[-1.7, 8, 74, 62], [-1.0, 16, 118, 96], [-.4, 78, 172, 142], [.1, 172, 214, 192], [.45, 232, 236, 226], [.7, 246, 243, 232]], float)


def draw(Z, v, W=1280, H=720, ss=2):
    im = Image.new("RGB", (W * ss, H * ss), "white"); d = ImageDraw.Draw(im); X, Y, D = v.proj(gx, gy, Z); px = (X / 14.2222 + .5) * W * ss; py = (.5 - Y / 8) * H * ss
    q = (Z[1:, 1:] + Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:]) / 4; dx = (Z[:-1, 1:] - Z[:-1, :-1]) * G / 2 * v.zs; dy = (Z[1:, :-1] - Z[:-1, :-1]) * G / 2 * v.zs; n = np.sqrt(1 + dx ** 2 + dy ** 2); sh = np.clip(.62 + .42 * (1 - .55 * dx + .55 * dy) / n / 1.27, .45, 1.06)
    C = np.stack([np.interp(q, STOPS[:, 0], STOPS[:, k]) for k in (1, 2, 3)], -1) * sh[..., None]; C = np.clip(C, 0, 255).astype(int); dep = (D[1:, 1:] + D[:-1, :-1]) / 2
    for k in np.argsort(-dep.ravel()):
        i, j = divmod(k, G - 1)
        if not SEEN[i, j]: continue
        d.polygon([(px[i, j], py[i, j]), (px[i, j + 1], py[i, j + 1]), (px[i + 1, j + 1], py[i + 1, j + 1]), (px[i + 1, j], py[i + 1, j])], fill=tuple(C[i, j]))
    return np.asarray(im.resize((W, H), Image.LANCZOS))


def roll(Z, start, steps=900, seed=0, T0=.5, T1=.03, s=.05):
    """Metropolis walk with slow cooling; an illustration of a noisy descent."""
    g = np.random.default_rng(seed); p = np.array(start, float); out = [p.copy()]
    for k in range(steps):
        T = T0 * (T1 / T0) ** (k / steps); q = np.clip(p + g.normal(0, s, 2), -1, 1)
        if g.random() < np.exp(min(0, -(height(Z, *q) - height(Z, *p)) / T)): p = q
        out.append(p.copy())
    o = np.array(out); k = np.ones(15) / 15; return np.stack([np.convolve(np.pad(o[:, i], 7, "edge"), k, "valid") for i in (0, 1)], 1)
