"""Local end-to-end smoke test for the already running app."""
import json
from urllib import request, error
from pathlib import Path
from time import perf_counter

client = request.build_opener(request.ProxyHandler({}))
BASE = "http://127.0.0.1:8917"


def post(path, **data):
    req = request.Request(BASE+path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return client.open(req, timeout=120)


with client.open(BASE, timeout=5) as response:
    assert b"Landscape overlap" in response.read()
with client.open(BASE+"/api/health", timeout=5) as response:
    h = json.load(response)
    assert h["ready"] and h["vocab"] == 150000 and h["retrieval_cache"] is False
    print(h)
try:
    post("/api/search", word="no_such_word_164291")
    raise AssertionError("Invalid word accepted")
except error.HTTPError as e:
    assert e.code == 404
with post("/api/compare", word="King", other="queen") as response:
    pair = json.load(response)
    assert len(pair["surfaces"]["queen"]) == 21
    assert all(len(s) == 64 for s in pair["surfaces"]["king"])
    print("king / queen", pair["distance"])
t = perf_counter()
last = 0
with post("/api/search", word="king") as response:
    for line in response:
        row = json.loads(line)
        assert row["scanned"] > last
        if not last:
            print("First response", perf_counter()-t, "s")
        last = row["scanned"]
assert row["finished"] and last == 149999 and len(row["top"]) == 10
assert len(row["surfaces"]) == 11
assert abs(next(x["distance"] for x in row["top"] if x["word"] == "queen")-pair["distance"]) < 1e-6
reference = Path(__file__).resolve().parents[1]/"experiments/w2e/corpus103/thrml_uncached_retrieval_king.json"
if reference.exists():
    expected = json.loads(reference.read_text())["thrml_top10"]
    for x, y in zip(row["top"], expected, strict=True):
        assert x["word"] == y["word"] and abs(x["distance"] + y["score"]) < 1e-6
    print("All ten scores and ranks match uncached benchmark")
print("Server seconds",row["elapsed"],"THRML seconds",row["sampling"],"client seconds",perf_counter()-t)
print(row["top"])
