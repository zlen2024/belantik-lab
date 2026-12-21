"""Narasi VoxCPM2 di Modal L4, satu klip setiap beat, dengan suara rujukan daripada pembukaan S0101 (Gemini TTS, Charon).
modal run vox.py --ids S0803_0,S1104_2 --seeds 7,11 --allseeds      # sampel
modal run vox.py --frm S0803                                       # semua beat mulai babak itu yang belum ada
Output: build/vox/<Babak>_<beat>.wav (mono s16 24 kHz) + .json. Kelajuan suara tidak pernah diubah."""
import io, json, subprocess, sys, wave
from pathlib import Path
import modal

CPS = 13.2; NREF = 2
app = modal.App("word-energy-voxcpm2")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg")
         .pip_install("voxcpm==2.0.3", "soundfile", "huggingface_hub[hf_transfer]")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"}))
cache = modal.Volume.from_name("voxcpm2-cache", create_if_missing=True)


@app.function(gpu="L4", image=image, volumes={"/cache": cache}, timeout=3600, max_containers=9)
def synth(ref: bytes, ref_text: str, items: list, seeds: list, allseeds: bool, compare: dict):
    """Pulangkan [(id, seed, saat, jangka, sim, wav)]. sim = kosinus embedding penutur (WavLM-SV) dengan rujukan."""
    import tempfile, time, librosa, soundfile as sf, torch
    from transformers import AutoFeatureExtractor, WavLMForXVector
    from voxcpm import VoxCPM
    t0 = time.time(); model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); sr = model.tts_model.sample_rate
    sv = "microsoft/wavlm-base-plus-sv"; fe = AutoFeatureExtractor.from_pretrained(sv); xv = WavLMForXVector.from_pretrained(sv).cuda().eval()
    def emb(x, r):
        x = librosa.resample(x.astype("float32"), orig_sr=r, target_sr=16000)
        with torch.no_grad(): return torch.nn.functional.normalize(xv(**fe(x, sampling_rate=16000, return_tensors="pt").to("cuda")).embeddings, dim=-1)[0]
    p = Path(tempfile.mkdtemp()) / "ref.wav"; p.write_bytes(ref); e0 = emb(*sf.read(str(p))); out = []
    for k, b in compare.items(): print("banding", k, round(float(e0 @ emb(*sf.read(io.BytesIO(b)))), 3))
    import numpy as np
    def f0(x, r):
        x = librosa.resample(x.astype("float32"), orig_sr=r, target_sr=24000); o = []
        for i in range(0, len(x) - 1200, 2400):
            y = x[i:i + 1200] - x[i:i + 1200].mean()
            if y.std() < .02: continue
            a = np.correlate(y, y, "full")[1199:]; k = 80 + a[80:340].argmax()
            if a[k] > .5 * a[0]: o.append(24000 / k)
        return float(np.median(o)) if o else 1.
    fr = f0(*sf.read(str(p))); print(f"nada rujukan {fr:.0f}")
    print(f"muat {time.time() - t0:.0f}s")
    for ident, text in items:
        want = len(text.replace(" ", "")) / CPS; got = []
        for s in seeds:
            torch.manual_seed(s); t1 = time.time()
            w = model.generate(text=text, prompt_wav_path=str(p), prompt_text=ref_text, reference_wav_path=str(p), cfg_value=2.0, inference_timesteps=10)
            d = len(w) / sr; sim = float(e0 @ emb(w, sr)); hz = f0(w, sr); off = abs(float(np.log(hz / fr))); dok = .82 * want <= d <= 1.5 * want; ok = dok and off < .14
            print(f"{ident} seed {s}: {d:.1f}s jangka {want:.1f}s sim {sim:.3f} nada {hz:.0f} GPU {time.time() - t1:.0f}s", flush=True); got.append((not dok, off, s, d, sim, w))
            if ok and not allseeds: break
        for bad, _, s, d, sim, w in (got if allseeds else [min(got, key=lambda g: g[:2])]):
            b = io.BytesIO(); sf.write(b, w, sr, format="WAV")
            q = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", "-f", "wav", "-bitexact", "pipe:1"], input=b.getvalue(), capture_output=True, check=True).stdout
            out.append((ident, s, round(d, 2), round(want, 2), round(sim, 3), q))
    return out


@app.local_entrypoint()
def main(ids: str = "", frm: str = "", seeds: str = "7,11,23,42", allseeds: bool = False, per: int = 12, out: str = "vox", compare: str = ""):
    here = Path(__file__).resolve().parent; sys.path.insert(0, str(here)); from script import scenes, speak
    sys.stdout.reconfigure(encoding="utf-8")
    R = here.parent; O = R / "build" / out; O.mkdir(parents=True, exist_ok=True); sc = scenes()
    txt = {f"{n}_{i}": speak(b) for n, v in sc.items() for i, b in enumerate(v)}
    want = ids.split(",") if ids else [k for k in txt if frm and k.split("_")[0] >= frm and not (O / f"{k}.wav").exists()]
    end = json.loads((R / "build/timing.json").read_text())["S0101"]["beats"][NREF] - .9 if not (R / "audio/ref.wav").exists() else 0
    if end:
        with wave.open(str(R / "audio/S0101.wav")) as w: pcm = w.readframes(int(end * 24000))
        with wave.open(str(R / "audio/ref.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    ref = (R / "audio/ref.wav").read_bytes(); rt = " ".join(txt[f"S0101_{i}"] for i in range(NREF)); sd = [int(s) for s in seeds.split(",")]
    cmp_ = {c: (R / "audio" / f"{c}.wav").read_bytes() for c in compare.split(",") if c}
    gs = [[(i, txt[i]) for i in want[k:k + per]] for k in range(0, len(want), per)]; print(len(want), "beat,", len(gs), "kumpulan")
    for r in synth.starmap([(ref, rt, g, sd, allseeds, cmp_) for g in gs], order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception): print("GAGAL", r); continue
        for i, s, d, w, sim, b in r:
            f = O / (f"{i}_s{s}.wav" if allseeds else f"{i}.wav"); f.write_bytes(b); f.with_suffix(".json").write_text(json.dumps(dict(seed=s, sec=d, want=w, sim=sim, text=txt[i])))
    print("siap")
