"""Driver logic with a fake Modal function: nothing goes over the network, nothing is paid. Checks the gates, the ledger and the failure path."""
import sys, tempfile, json, shutil; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.argv = ["modal", "--part", "final", "--fetch"]; import modal_sim as m; W = Path(tempfile.mkdtemp(prefix="simdrv")); o = {}
try:
    m.LEDGER = W / "budget.json"; m.OUT = W; f = m.main.info.raw_f; m.pull = lambda *a: None; m.files = lambda part: [(H / "sim.py", "x")]; log = []
    class Call:
        def __init__(s, n): s.n = n
        def get(s):
            if "K0.0" in s.n and s.n.endswith("s2"): raise RuntimeError("fake timeout")
            return dict(wall=1000., status="finished", device="fake")
    class Fn:
        def with_options(s, **k): s.k = k; return s
        def spawn(s, n, a, lim, launch): L = json.loads(m.LEDGER.read_text()); log.append((n, s.k["timeout"], lim, L["entries"][-1]["state"], L["entries"][-1]["usd"])); return Call(n)
    m.train = Fn()
    def go(tag, **k):
        try: f(**dict(dict(part="final", yes=True), **k)); o[tag] = "launched"
        except AssertionError as e: o[tag] = str(e)
    go("as delivered"); m.PARTS["final"] = [dict(a, lr=-18, update="pooled_reads") for a in m.PARTS["final"]]; m.UPDATE = "pooled_reads"; go("code not committed"); m.committed = lambda fs: (True, "fake"); go("no --yes", yes=False); assert not log
    m.LEDGER.write_text(json.dumps(dict(cap_usd=5., entries=[dict(launch="old", usd=1.0)]))); go("USD 1 already spent"); assert not log
    m.LEDGER.unlink(); go("all gates open"); o["containers"] = len(log); o["reserved before spawn"] = log[0][3:]; o["timeouts"] = [x[1] for x in log]; e = json.loads(m.LEDGER.read_text())["entries"][0]; o["ledger after"] = (e["usd"], e["state"]); o["expected ledger"] = round(7 * 1060 * m.USD_S + m.preempted([a for a in m.PARTS["final"] if a["K"] == 0][2]), 4)
finally: shutil.rmtree(W)
print(json.dumps(o, indent=1))
