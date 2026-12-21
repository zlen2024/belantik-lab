"""Jana NARRATION_SCRIPT.md dan STORYBOARD.md daripada kod babak + build/manifest.json."""
import ast, glob, json, re
from pathlib import Path
from chapters import CH
R = Path(__file__).resolve().parents[1]; man = json.loads((R / "build/manifest.json").read_text(encoding="utf-8")); cue = json.loads((R / "build/cues.json").read_text(encoding="utf-8"))
st = {k: (t, d) for k, t, d, _ in man["scenes"]}; hm = lambda t: f"{int(t // 60):02}:{int(t % 60):02}"
TIER = dict(classical="CLASSICAL", thrml="THRML simulator", illus="ilustrasi", lean="LEAN", chip="Z1 topology/target", none="belum diuji")
VIS = dict(Axes="carta paksi", bars="carta bar", forest="plot CI", table="jadual", card="kad run", curve="lengkung tenaga", spin="spin", node="graf node", M="formula", word="kad perkataan", MathTex="formula")
sc = {}
for f in sorted(glob.glob(str(R / "src/b[0-9]*.py"))):
    for c in ast.parse(Path(f).read_text(encoding="utf-8")).body:
        if not isinstance(c, ast.ClassDef): continue
        chap = next(n.value.value for n in c.body if isinstance(n, ast.Assign) and n.targets[0].id == "chap"); ev = []
        for n in ast.walk(c):
            if isinstance(n, ast.Call):
                a = getattr(n.func, "attr", None) or getattr(n.func, "id", None); ev.append(((n.lineno, n.col_offset), a, n))
        fr = [dict(title="(pembuka)", src="", tier="", vis=[], say=[])]
        for _, a, n in sorted(ev, key=lambda e: e[0]):
            if a == "head":
                v = [ast.literal_eval(x) for x in n.args[:3]] + ["", ""]; tr = v[2] if len(n.args) > 2 else next((ast.literal_eval(k.value) for k in n.keywords if k.arg == "tier"), "")
                fr.append(dict(title=v[0], src=v[1] if len(n.args) > 1 else "", tier=", ".join(TIER.get(x, x) for x in ([tr] if isinstance(tr, str) else tr)), vis=[], say=[]))
            elif a == "say": fr[-1]["say"].append(n.args[0].value)
            elif a in VIS and VIS[a] not in fr[-1]["vis"]: fr[-1]["vis"].append(VIS[a])
        if not fr[0]["say"]: fr[1]["vis"] = list(dict.fromkeys(fr[0]["vis"] + fr[1]["vis"])); fr = fr[1:]
        sc[c.name] = (chap, fr)
N = ["# Skrip narasi: Word Energy", "", f"Dijana daripada `src/b01.py`–`b12.py`. Tempoh video {hm(man['total'])}. Nombor ditulis seperti pada skrin; `script.py` menukarnya kepada sebutan Melayu untuk TTS.", ""]
S = ["# Storyboard mengikut bab", "", "Setiap baris ialah satu paparan. Tahap bukti ialah label yang muncul di kanan atas skrin.", ""]
for k, t, q in CH:
    N += [f"## Bab {k}: {t}", ""]; S += [f"## Bab {k}: {t}", "", f"Kad bab 4 saat: *{q}*", "", "| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |", "|---|---|---|---|---|---|---|"]
    for n, (chap, fr) in sc.items():
        if int(n[1:3]) != k: continue
        t0, _ = st[n]; N += [f"### {n} · {chap.split(' · ', 1)[1]} ({hm(t0)})", ""]; b = 0
        for x in fr:
            c = next((z for z in cue[n] if z["beat"] == b), None); tm = hm(t0 + c["t0"]) if c else ""
            first = re.split(r"(?<=[.?!])\s", x["say"][0])[0] if x["say"] else ""
            S.append(f"| {tm} | {n} | {x['title']} | {', '.join(x['vis']) or 'teks dan bentuk'} | {x['tier'] or '—'} | {x['src'].replace('|', '/') or '—'} | {first.replace('|', '/')} |")
            for s in x["say"]: N += [s, ""]; b += 1
    S.append("")
(R / "NARRATION_SCRIPT.md").write_text("\n".join(N), encoding="utf-8"); (R / "STORYBOARD.md").write_text("\n".join(S), encoding="utf-8")
print("ok", len(sc), "babak")
