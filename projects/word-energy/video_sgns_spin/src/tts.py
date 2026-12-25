"""Narasi Gemini TTS: satu WAV setiap babak dalam audio/. Key dibaca secara private dan tidak pernah dicetak.
python tts.py [--model M] [--out DIR] [-j N] [Babak ...]"""
import argparse, hashlib, json, os, re, sys, threading, time, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from google import genai
from google.genai import types
from script import scenes, speak

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-3.1-flash-tts-preview"; VOICE = "Charon"
STYLE = "Baca sebagai pencerita dokumentari sains, tenang, jelas dan mesra, dalam Bahasa Melayu Malaysia. Istilah teknikal disebut dalam Bahasa Inggeris:\n\n"


def keys():
    return [l.split("=", 1)[1].strip().strip("\"'") for l in open(Path.home() / ".api-key-store.env", encoding="utf8") if l.startswith("GEMINI_API_KEY")]


def safe(e, ks):
    s = str(e)
    for k in ks: s = s.replace(k, "***")
    return re.sub(r"\s+", " ", s)


def one(name, text, a, ks, dead):
    p = Path(a.out) / f"{name}.wav"; meta = p.with_suffix(".json"); h = hashlib.sha256((text + a.model + VOICE).encode()).hexdigest()
    if p.exists() and meta.exists() and json.loads(meta.read_text())["sha"] == h: return name, "sedia ada"
    err = ""; k = hash(name) % len(ks)
    for t in range(8):
        live = [i for i in range(len(ks)) if i not in dead]
        if not live: return name, "KUOTA HABIS " + err
        i = live[(k + t) % len(live)]
        try:
            cl = genai.Client(api_key=ks[i]); r = cl.models.generate_content(model=a.model, contents=STYLE + text, config=types.GenerateContentConfig(
                response_modalities=["AUDIO"], speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)))))
            c = r.candidates[0]
            if not c.content or not c.content.parts: err = f"tiada audio: {c.finish_reason}"; continue
            pcm = b"".join(q.inline_data.data for q in c.content.parts if q.inline_data); sec = len(pcm) / 48000; wpm = len(text.split()) / sec * 60
            if not 85 < wpm < 220: err = f"kadar pelik {wpm:.0f} wpm"; continue
            with wave.open(str(p), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
            meta.write_text(json.dumps({"sha": h, "model": a.model, "voice": VOICE, "sec": round(sec, 2), "finish": str(c.finish_reason)}))
            return name, f"OK {sec:.1f}s {wpm:.0f}wpm cubaan {t + 1}"
        except Exception as e:
            s = safe(e, ks); err = s[:220]
            if "429" in s:
                if "PerDay" in s or "per_day" in s: dead.add(i); print("key", i, "had harian", flush=True)
                else:
                    m = re.search(r"retry in ([\d.]+)s", s); time.sleep(min(65, float(m[1]) + 1 if m else 20))
            else: time.sleep(4)
    return name, "GAGAL " + err


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    q = argparse.ArgumentParser(); q.add_argument("--model", default=MODEL); q.add_argument("--out", default=str(ROOT / "audio")); q.add_argument("-j", type=int, default=2); q.add_argument("s", nargs="*"); a = q.parse_args()
    Path(a.out).mkdir(exist_ok=True, parents=True); sc = scenes(); ks = keys(); dead = set(); bad = 0
    with ThreadPoolExecutor(a.j) as ex:
        for n, m in ex.map(lambda n: one(n, "\n\n".join(speak(x) for x in sc[n]), a, ks, dead), a.s or list(sc)):
            print(n, m, flush=True); bad += not (m.startswith("OK") or m.startswith("sedia"))
    sys.exit(bool(bad))
