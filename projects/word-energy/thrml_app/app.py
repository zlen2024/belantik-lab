"""Local Word2Energy v1 explorer. Single CPU worker, no precomputed retrieval index."""
from contextlib import asynccontextmanager
import asyncio
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

from sampler import BATCH, SAMPLES, WARMUP, SEED, make_sampler, roots, exact_selector, np
from model.energy_embedding import EnergyEmbedding
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"


class Engine:
    def __init__(self):
        config = json.loads((MODEL / "config.json").read_text())
        for name, key in [("model.safetensors", "model_sha256"), ("vocab.json", "vocab_sha256")]:
            with (MODEL / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != config[key]:
                    raise RuntimeError(f"Invalid checksum for {name}")
        model = EnergyEmbedding(MODEL)
        self.vocab, self.index = model.vocab, model.index
        self.h = model.weights["visible_bias"]
        self.j = model.weights["selector_coupling"]
        self.a = model.weights["selector_bias"]
        n = len(self.vocab)
        if (n != 150000 or len(self.index) != n or self.h.shape != (n, 128)
                or self.j.shape != (n, 21, 6) or self.a.shape != (n, 21)):
            raise RuntimeError("Unsupported model layout")
        self.sample = make_sampler()
        rows = np.arange(BATCH)
        estimate = self.selectors(rows)
        truth = exact_selector(self.h[rows], self.j[rows], self.a[rows])
        self.rmse = float(np.sqrt(np.mean((estimate - truth)**2)))
        if not 0 <= self.rmse < .04:
            raise RuntimeError(f"THRML startup check failed: {self.rmse}")

    def selectors(self, ids):
        return np.asarray(self.sample(self.h[ids], self.j[ids], self.a[ids], ids.astype(np.uint32)))

    def encode(self, ids):
        padded = np.pad(ids, (0, BATCH-len(ids)), mode="edge")
        t = perf_counter()
        p = self.selectors(padded)[:len(ids)]
        elapsed = perf_counter() - t
        blocks, free = roots(self.h[ids], self.j[ids], p)
        return blocks, free, elapsed


def distances(blocks, free, anchor):
    d = -np.log(np.clip((blocks*anchor[0]).sum(axis=-1), 1e-30, 1.)).sum(axis=-1, dtype=np.float64)
    d -= np.log(np.clip((free*anchor[1]).sum(axis=-1), 1e-30, 1.)).sum(axis=-1, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite distances")
    return d


def surface(block):
    # The client orders the 64 states by Gray code on each axis.
    return (-2*np.log(np.maximum(block, 1e-30))).astype(float).round(5).tolist()


class Search:
    def __init__(self, engine, query):
        self.engine = engine
        self.q = engine.index[query]
        self.query = query
        self.ids = np.r_[self.q, np.arange(self.q), np.arange(self.q+1, len(engine.vocab))]
        self.best = []
        self.done = 0
        self.sampling = 0.
        self.started = perf_counter()

    def step(self):
        ids = self.ids[self.done:self.done+BATCH]
        blocks, free, elapsed = self.engine.encode(ids)
        self.sampling += elapsed
        if not self.done:
            self.anchor = blocks[0].copy(), free[0].copy()
        d = distances(blocks, free, self.anchor)
        d[ids == self.q] = np.inf
        for i in np.lexsort((ids, d))[:10]:
            if np.isfinite(d[i]):
                self.best.append((float(d[i]), int(ids[i]), blocks[i].copy()))
        self.best.sort(key=lambda item: item[:2])
        del self.best[10:]
        self.done += len(ids)

    def snapshot(self):
        finished = self.done == len(self.ids)
        out = dict(query=self.query, scanned=self.done-1, total=len(self.ids)-1,
                   elapsed=round(perf_counter()-self.started, 3), sampling=round(self.sampling, 3),
                   finished=finished, top=[{"word": self.engine.vocab[i], "distance": d}
                                          for d, i, _ in self.best])
        if finished or self.done == BATCH:
            out["surfaces"] = {self.query: surface(self.anchor[0])}
            out["surfaces"].update({self.engine.vocab[i]: surface(b) for _, i, b in self.best})
        return out


@asynccontextmanager
async def lifespan(app):
    app.state.engine = await asyncio.to_thread(Engine)
    app.state.lock = asyncio.Lock()
    yield


app = FastAPI(title="Word2Energy · THRML CPU", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
async def health():
    engine = app.state.engine
    return dict(ready=True, model="word2energy-v1", simulator="THRML CPU", vocab=len(engine.vocab),
                seed=SEED, warmup=WARMUP, samples=SAMPLES, batch=BATCH, retrieval_cache=False,
                fixture_rmse=engine.rmse, busy=app.state.lock.locked())


class Query(BaseModel):
    word: str = Field(min_length=1, max_length=128)


def validate(word):
    word = word.strip().lower()
    if word not in app.state.engine.index:
        raise HTTPException(404, "Word outside the v1 vocabulary. Try king, cat or music.")
    return word


@app.post("/api/search")
async def search(data: Query, request: Request):
    word = validate(data.word)

    async def stream():
        try:
            async with app.state.lock:
                run = Search(app.state.engine, word)
                while run.done < len(run.ids):
                    if await request.is_disconnected():
                        return
                    await asyncio.to_thread(run.step)
                    if run.done == BATCH or run.done % (BATCH*6) == 0 or run.done == len(run.ids):
                        yield json.dumps(run.snapshot(), allow_nan=False, separators=(",", ":")) + "\n"
        except Exception:
            logging.exception("THRML retrieval failed")
            yield json.dumps({"error": "Search interrupted. Please retry."}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


class Pair(Query):
    other: str = Field(min_length=1, max_length=128)


@app.post("/api/compare")
async def compare(data: Pair):
    left, right = validate(data.word), validate(data.other)
    engine = app.state.engine
    ids = np.array([engine.index[left], engine.index[right]])
    blocks, free, seconds = await asyncio.to_thread(engine.encode, ids)
    d = distances(blocks, free, (blocks[0], free[0]))
    return dict(query=left, other=right, distance=float(d[1]) if left != right else 0.,
                sampling=seconds, surfaces={left: surface(blocks[0]), right: surface(blocks[1])})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8917, log_level="info")

