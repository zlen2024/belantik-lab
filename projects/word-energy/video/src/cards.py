"""Jana komposisi HyperFrames bagi 12 kad bab (satu timeline, 4 s setiap kad)."""
import math
from pathlib import Path
from chapters import CH, CARD
R = Path(__file__).resolve().parents[1] / "cards"; n = len(CH)
f = lambda z: .12 * (z * z - 4) ** 2
pts = " ".join(f"{'M' if i == 0 else 'L'}{640 + 210 * z:.1f} {650 - 70 * f(z):.1f}" for i, z in enumerate([-3 + 6 * k / 120 for k in range(121)]))
sec, js = [], []
for i, (k, t, q) in enumerate(CH):
    s = i * CARD
    dots = "".join(f'<i class="d {"on" if j < i else "now" if j == i else ""}"></i>' for j in range(n))
    sec.append(f'''<section id="c{k}" class="clip" data-start="{s}" data-duration="{CARD}" data-track-index="0"><svg class="land" viewBox="0 0 1280 720"><path id="p{k}" d="{pts}" pathLength="1"/><circle id="b{k}" r="9" cx="0" cy="0"/></svg>
<div class="in"><div class="num" id="n{k}">BAB {k}</div><h1 id="t{k}">{t}</h1><p id="q{k}">{q}</p></div><div class="dots" id="d{k}">{dots}</div></section>''')
    js.append(f'card({k},{s});')
html = f'''<!doctype html>
<html lang="ms"><head><meta charset="UTF-8"/><meta name="viewport" content="width=1280, height=720"/><title>Kad bab Word Energy</title>
<script src="assets/gsap.min.js"></script>
<style>
@font-face{{font-family:"Inter";src:url("assets/inter-700.woff2") format("woff2");font-weight:700}}
@font-face{{font-family:"Inter";src:url("assets/inter-400.woff2") format("woff2");font-weight:400}}
body{{margin:0;background:#0B1220;color:#EEF3FB;font-family:"Inter",sans-serif}}
#root{{position:relative;width:100%;height:100%;overflow:hidden;background:#0B1220}}
.clip{{position:absolute;inset:0}}
.land{{position:absolute;inset:0;width:1280px;height:720px}}
.land path{{fill:none;stroke:#FFD166;stroke-width:4;stroke-dasharray:1;stroke-dashoffset:1;opacity:.55}} .land circle{{fill:#EEF3FB}}
.in{{position:absolute;left:96px;right:96px;top:150px;display:flex;flex-direction:column;gap:18px}}
.num{{font-weight:700;font-size:30px;letter-spacing:6px;color:#5BA8FF}} h1{{margin:0;font-weight:700;font-size:66px;line-height:1.1}} p{{margin:0;font-size:32px;color:#C4D2E8}}
.dots{{position:absolute;left:96px;bottom:34px;display:flex;gap:12px}} .d{{display:block;width:34px;height:6px;border-radius:3px;background:#33476B}} .d.on{{background:#5BA8FF}} .d.now{{background:#FFD166}}
</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-width="1280" data-height="720" data-duration="{n * CARD}">
{"".join(sec)}
</div>
<script>
const tl=gsap.timeline({{paused:true}});
const f=z=>.12*(z*z-4)**2;
function card(k,s){{
 tl.fromTo("#n"+k,{{x:-30,opacity:0}},{{x:0,opacity:1,duration:.5,ease:"power3.out"}},s+.1);
 tl.fromTo("#t"+k,{{y:34,opacity:0}},{{y:0,opacity:1,duration:.6,ease:"power3.out"}},s+.25);
 tl.fromTo("#q"+k,{{opacity:0}},{{opacity:1,duration:.6}},s+.85);
 tl.fromTo("#p"+k,{{strokeDashoffset:1}},{{strokeDashoffset:0,duration:1.4,ease:"power2.inOut"}},s+.2);
 const o={{z:-2.9}},b=document.getElementById("b"+k);
 const put=()=>{{b.setAttribute("cx",640+210*o.z);b.setAttribute("cy",650-70*f(o.z)-11)}}; put();
 tl.fromTo(o,{{z:-2.9}},{{z:-2,duration:.9,ease:"bounce.out",onUpdate:put}},s+.5);
 tl.fromTo(o,{{z:-2}},{{z:2,duration:1.3,ease:"power2.inOut",onUpdate:put,immediateRender:false}},s+1.7);
}}
{"".join(js)}
window.__timelines["main"]=tl;
</script></body></html>'''
(R / "index.html").write_text(html, encoding="utf-8"); print("ok", n * CARD, "s")
