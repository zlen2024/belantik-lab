import json,os
for l in open(os.path.join(os.path.dirname(__file__),"res.jsonl")):
    o=json.loads(l)
    if o["cf"]: print(o["n"],f"| {o['mturk']:.1f} {o['simverb']:.1f} {o['mean']:.1f} | {o['rho']:.3f} {o['r10']:.3f} {o['r10_raw']:.3f} {o['sec']}s")
