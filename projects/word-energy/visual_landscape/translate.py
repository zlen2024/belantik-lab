"""One-time edit of template.html: English by default, Malay behind a button."""
import re; from pathlib import Path
f = Path(__file__).resolve().parent / "template.html"; s = f.read_text(encoding="utf8")
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
P = [l.split(" || ") for l in '''Setiap perkataan ada energy landscape sendiri || Every word has its own energy landscape
Halaman ini mengira terus daripada model <b>word2energy</b> di Hugging Face: 5,000 perkataan, 48 nombor setiap satu. Lembah yang dalam bermaksud model menjangka perkataan itu muncul berdekatan dengan perkataan yang dipilih. || This page computes everything from the <b>word2energy</b> model on Hugging Face: 5,000 words, 48 numbers each. A deep valley means the model expects that word to appear near the word you picked.
Daripada skip-gram kepada embedding || From skip-gram to embedding
Kuiz semasa latihan || Quiz during training
Pasangan perkataan ini sebenar atau rawak? || Is this pair of words real or random?
Soalan yang sama, dijawab oleh spin hub <i>y</i> || The same question, answered by the hub spins <i>y</i>
Diketepikan selepas latihan || Set aside after training
Jadual konteks dan kuiz || The context table and the quiz
Jadual konteks <i>g</i> dan kuiz || The context table <i>g</i> and the quiz
Embedding yang tinggal || The embedding that remains
Satu titik: senarai nombor || One point: a list of numbers
48 field <i>h</i>. Bersama graf spin yang sama untuk semua perkataan, ia menjadi satu fungsi tenaga E(t) || 48 fields <i>h</i>. With the spin graph, which is the same for every word, they define an energy function E(t)
Fail di Hugging Face menyimpan kedua-dua jadual, <i>h</i> dan <i>g</i>. Di bawah, <i>g</i> digunakan hanya untuk meletakkan 5,000 perkataan lain di dalam landscape. || The Hugging Face file keeps both tables, <i>h</i> and <i>g</i>. Below, <i>g</i> is used only to place the other words inside a landscape.
Bandingkan dua landscape || Compare two landscapes
Lembah, tenaga rendah || Valley, low energy
Tanah tinggi || High ground
Seret untuk memutar kedua-dua peta. Hala tetikus pada peta untuk membaca satu perkataan. || Drag to turn both maps. Point at a map to read one word.
Kedudukan perkataan pada peta sama di kiri dan kanan, disusun dengan t-SNE supaya perkataan yang serupa berdekatan. Titik ialah tenaga sebenar. Permukaan dilicinkan daripada titik berdekatan dan condong kepada yang paling rendah, jadi ia ilustrasi. Skala tinggi dan warna sama untuk semua perkataan. || Words sit at the same place on both maps, arranged with t-SNE so that similar words are close. The marked points are model energies. The surface is smoothed from nearby points and leans towards the lowest ones, so it is an illustration. Height and colour use one scale for all words.
Tenaga rendah bermaksud <b>muncul berdekatan</b>, bukan semestinya sinonim. Lajur kanan ialah carian biasa: cosine antara vector h + g. || Low energy means <b>expected nearby in text</b>, not necessarily a synonym. The last two columns are the ordinary search: cosine between the vectors h + g.
Graf spin sebenar di atas papan catur Z1 || The real spin graph on the Z1 chessboard
Petak gelap dan cerah ialah dua kumpulan yang dikemas kini bergilir-gilir. Setiap coupling menghubungkan petak gelap dengan petak cerah. Klik satu kumpulan pada papan untuk membesarkannya. || Dark and light squares are the two groups that are updated in turn. Every coupling joins a dark square to a light one. Click a group on the board to enlarge it.
Klik untuk membalikkan spin konteks: || Click to flip a context spin:
Tenaga E(t) mengikut langkah || Energy E(t) at each step
<b>Kenapa spin tidak terus jatuh ke dasar?</b> Pada suhu latihan, spin masih banyak bergoyang dan tenaganya berlegar dekat 0, sebab corak rawak jauh lebih banyak daripada corak di dasar. Butang itu menjalankan block Gibbs pada seluruh graf, 8 pusingan setiap langkah. || <b>Why don't the spins fall straight to the bottom?</b> At the training temperature the spins still move a lot and the energy stays near 0, because random patterns far outnumber the patterns near the bottom. That button runs block Gibbs sampling on the whole graph, 8 sweeps per step.
Penyejukan pula menurunkan suhu pada E(t), iaitu tenaga 48 spin konteks selepas spin lain dijumlahkan. Spin lain kemudian diisi mengikut kebarangkalian sebenar. Ia hanya untuk menunjukkan bentuk landscape dan tidak digunakan semasa latihan. Menyejukkan seluruh graf terus tidak sampai ke dasar dalam ujian kami, sebab banyak hub tertutup. || Slow cooling lowers the temperature of E(t), the energy of the 48 context spins after the other spins are summed out. The other spins are then drawn from their exact probabilities. It only shows the shape of the landscape and was not used in training. Cooling the whole graph directly did not reach the bottom in our tests; many hubs were off at the end.
Kedudukan ini lulus semakan pada grid Z1 ideal. Ini bukan larian pada chip; semua kiraan dibuat dalam browser. Tenaga 0 ialah aras purata corak rawak. || The placement passes our check on an ideal Z1 grid. This is not a chip run; everything is computed in your browser. Energy 0 is the average level of random patterns.
Perkataan kiri || Left word
Perkataan kanan || Right word
Rawakkan spin || Randomise spins
Sampling pada suhu latihan || Sample at training temperature
Sejukkan perlahan-lahan || Cool slowly
Pergi ke dasar || Go to the bottom
+1 atau field positif || +1 or positive field
−1 atau field negatif || −1 or negative field
coupling positif, mahu sama || positive coupling, prefers equal
coupling negatif, mahu berlawanan || negative coupling, prefers opposite
Garis lebih tebal: |J| lebih besar || Thicker line: larger |J|'''.split("\n")]
sp = lambda m, e: f'<span lang="en">{e}</span><span lang="ms">{m}</span>'
i, j = s.index("<body>"), s.index("<script>"); body = s[i:j]
for m, e in P:
    body, n = re.subn(r"(?<=>)(\s*)" + re.escape(m) + r"(\s*)(?=<)", lambda q: q[1] + sp(m, e) + q[2], body); assert n == 1, (n, m)
def b(a, c):
    global body; assert body.count(a) == 1, a; body = body.replace(a, c)
b('Inilah model bagi <b class="wa"></b>: 271 spin pada tapak masing-masing, disambung oleh 414 coupling. Yang berubah mengikut perkataan hanya 48 field pada spin <b>s</b>. Tempat spin dan kekuatan coupling sama untuk semua perkataan.',
  sp('Inilah model bagi <b class="wa"></b>: 271 spin pada tapak masing-masing, disambung oleh 414 coupling. Yang berubah mengikut perkataan hanya 48 field pada spin <b>s</b>. Tempat spin dan kekuatan coupling sama untuk semua perkataan.', 'This is the model for <b class="wa"></b>: 271 spins on their own sites, joined by 414 couplings. Only the 48 fields on the <b>s</b> spins change from word to word. The places of the spins and the strengths of the couplings are the same for every word.'))
b("Warna spin<select", sp("Warna spin", "Spin colour") + "<select"); b(">Keadaan sekarang, +1 atau −1<", "><"); b(">Field, iaitu nombor yang disimpan<", "><")
b("Tenaga sekarang <b", sp("Tenaga sekarang", "Energy now") + " <b"); b("</b>, dasar <b", "</b>, " + sp("dasar", "bottom") + " <b")
b("<main>", '<main>\n<div class="lang"><button id="lang"></button></div>')
for a in (' aria-label="Papan Z1 dengan 271 spin dan 414 coupling"', ' aria-label="Wheel sebelumnya"', ' aria-label="Wheel seterusnya"', ' aria-label="Tenaga mengikut langkah sampling"'): b(a, "")
s = s[:i] + body + s[j:]
r('<html lang="ms">', '<html lang="en">'); r("<title>Energy landscape setiap perkataan: Word2Energy</title>", "<title>Energy landscape of every word: Word2Energy</title>")
r("#err{", "html[lang=en] [lang=ms],html[lang=ms] [lang=en]{display:none}.lang{display:flex;justify-content:flex-end}\n#err{")
r("const W=D.words", "let lang='en';const L=(e,m)=>lang=='en'?e:m;\nconst W=D.words"); r(",L=['#0e3d7e'", ",RL=['#0e3d7e'"); s = s.replace("dark()?K:L", "dark()?K:RL")
r("'Energy landscape untuk '+W[w]+'. Lembah paling dalam: '", "L('Energy landscape of ','Energy landscape untuk ')+W[w]+L('. Deepest valleys: ','. Lembah paling dalam: ')")
r("'<tr><th>Lembah paling dalam</th><th>Tenaga</th><th>Vector paling serupa</th><th>Cosine</th></tr>'", "`<tr><th>${L('Deepest valleys','Lembah paling dalam')}</th><th>${L('Energy','Tenaga')}</th><th>${L('Most similar vectors','Vector paling serupa')}</th><th>Cosine</th></tr>`")
r(": tenaga ${s.e[j]", ": ${L('energy','tenaga')} ${s.e[j]"); r("} dalam landscape ${W[s.w]}`", "} ${L('in the landscape of','dalam landscape')} ${W[s.w]}`")
r("TY={s:'perkataan',t:'konteks',y:'hub',a:'pembantu',b:'pembantu',c:'pembantu',r:'penyambung hub'}", "TY=c=>({s:L('word','perkataan'),t:L('context','konteks'),y:'hub',r:L('hub link','penyambung hub')})[c]||L('helper','pembantu')"); r("TY[role(i)]", "TY(role(i))"); r("}) di tapak (", "}) ${L('at site','di tapak')} ("); r("].length} coupling`;q.style", "].length} ${L('couplings','coupling')}`;q.style")
r("`Wheel ${b+1} daripada 16`", "`Wheel ${b+1} ${L('of','daripada')} 16`")
r("`Hub y${b} sekarang <b>${y>0?'+1':'−1'}</b>: coupling antara s dan t ${y>0?'<b>terbuka</b>, kesannya J = 1':'<b>tertutup</b>, kesannya 0'}. Field perkataan: $", "`Hub y${b} ${L('is now','sekarang')} <b>${y>0?'+1':'−1'}</b>: ${L('the coupling between s and t is','coupling antara s dan t')} ${y>0?L('<b>on</b>, net effect J = 1','<b>terbuka</b>, kesannya J = 1'):L('<b>off</b>, net effect 0','<b>tertutup</b>, kesannya 0')}. ${L('Word fields','Field perkataan')}: $")
i = s.index("{const T={},say={"); j = s.index("\n", i)
s = s[:i] + r'''function couplings(){const T={},hp=L('helper','pembantu'),to=L(' to ',' ke '),wd=L('word','perkataan'),cx=L('context','konteks'),say=k=>k=='ry'?L('hub to hub, through r','hub ke hub melalui r'):k[1]=='y'?hp+to+'hub':(k[1]=='s'?wd:cx)+to+hp;for(const[a,b,J]of Q.e){const k=[role(a),role(b)].sort().join('');(T[k]??=[J,0])[1]++}$('jt').innerHTML=`<tr><th>Coupling</th><th>J</th><th>${L('Count','Bilangan')}</th><th>${L('Joins','Menghubungkan')}</th></tr>`+Object.entries(T).map(([k,[J,n]])=>`<tr><td>${k[0]}–${k[1]}</td><td class=n>${J>0?'+':''}${fmt(J)}</td><td class=n>${n}</td><td>${say(k)}</td></tr>`).join('')}''' + s[j:]
r("[lo,'dasar']", "[lo,L('bottom','dasar')]"); r("x.clearRect", "x.clearRect") ; r("'langkah sampling (satu langkah = satu kemas kini pada papan)'", "L('sampling step (one step = one update of the board)','langkah sampling (satu langkah = satu kemas kini pada papan)')")
i = s.index("function stop(){"); j = s.index("\n", i)
s = s[:i] + "const LAB={run:['Sample at training temperature','Sampling pada suhu latihan'],cool:['Cool slowly','Sejukkan perlahan-lahan']};let act='';const lab=()=>{for(const k in LAB)$(k).textContent=act==k?L('Stop','Berhenti'):L(...LAB[k])};function stop(){clearInterval(timer);timer=null;act='';lab()}" + s[j:]
r("const was=timer&&$(id).textContent=='Berhenti';", "const was=act==id;"); r("$(id).textContent='Berhenti';", "act=id;lab();")
r('`"${x}" tiada dalam 5,000 perkataan model. Cuba perkataan Inggeris yang lebih biasa.`', '''L(`"${x}" is not among the model's 5,000 words. Try a more common English word.`,`"${x}" tiada dalam 5,000 perkataan model. Cuba perkataan Inggeris yang lebih biasa.`)''')
r("pick('a','music');pick('b','war');theme();", r'''function speak(l){lang=l;document.documentElement.lang=l;document.title=L('Energy landscape of every word: Word2Energy','Energy landscape setiap perkataan: Word2Energy');$('lang').textContent=L('Bahasa Melayu','English');$('lang').lang=L('ms','en')=='ms'?'ms-MY':'en-GB';$('err').textContent='';
 const o=$('mode').options;o[0].text=L('Current state, +1 or −1','Keadaan sekarang, +1 atau −1');o[1].text=L('Field, the stored number','Field, iaitu nombor yang disimpan');for(const[k,e,m]of[['cg','Z1 board with 271 spins and 414 couplings','Papan Z1 dengan 271 spin dan 414 coupling'],['cl','Energy at each sampling step','Tenaga mengikut langkah sampling'],['prev','Previous wheel','Wheel sebelumnya'],['next','Next wheel','Wheel seterusnya']])$(k).setAttribute('aria-label',L(e,m));
 lab();couplings();if(S.a.z){set('a',S.a.w);set('b',S.b.w);both();spins()}}
$('lang').onclick=()=>speak(L('ms','en'));speak('en');pick('a','music');pick('b','war');theme();''')
f.write_text(s, encoding="utf8", newline="\n")
