"""One standard Word2Vec run on the approved WT103 train articles."""
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from word_energy.w2e import big, corpus103, data, r0

OUT = big.OUT / "word2vec300_standard"


def build_corpus():
    path = OUT / "train.txt"
    manifest_path = OUT / "corpus.json"
    if path.exists() and manifest_path.exists():
        return path, json.loads(manifest_path.read_text())
    excluded = corpus103.wt2_train_titles()
    checksum = hashlib.sha256()
    articles = lines = tokens = 0
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        for title, paragraphs in corpus103.articles():
            split = hashlib.sha256(("w2e-103-dev|" + title).encode()).hexdigest()
            if title in excluded or int(split, 16) % 100 == 0:
                continue
            articles += 1
            for paragraph in paragraphs:
                words = data.TOK.findall(paragraph.lower())
                if not words:
                    continue
                line = (" ".join(words) + "\n").encode("ascii")
                stream.write(line)
                checksum.update(line)
                lines += 1
                tokens += len(words)
    if not tokens:
        raise RuntimeError("Empty approved training corpus")
    temporary.replace(path)
    info = {"articles": articles, "lines": lines, "tokens": tokens, "sha256": checksum.hexdigest()}
    manifest_path.write_text(json.dumps(info, indent=2))
    return path, info


def evaluate(vectors):
    vocab, idx, panel = big.load_panel()
    anchors = np.array([idx[entry["anchor"]] for entry in panel])
    gold = [set(idx[w] for w in entry["gold_in_vocab"]) for entry in panel]
    matched_ids = np.array([i for i, word in enumerate(vocab) if word in vectors], dtype=int)
    if len(matched_ids) < 11:
        raise RuntimeError("Insufficient covered vocabulary for top-10 evaluation")
    covered = np.zeros(len(vocab), dtype=bool)
    covered[matched_ids] = True
    scores = np.full((len(anchors), len(vocab)), -np.inf, dtype=np.float32)
    covered_anchors = np.flatnonzero(covered[anchors])
    candidates = vectors[[vocab[i] for i in matched_ids]]
    candidates /= np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-12)
    queries = vectors[[vocab[anchors[i]] for i in covered_anchors]]
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    scores[np.ix_(covered_anchors, matched_ids)] = queries @ candidates.T
    order = r0.rank_rows(scores, anchors)
    mrr, hit, recall = r0.metrics_from_order(order, gold)
    mrr[~covered[anchors]] = hit[~covered[anchors]] = recall[~covered[anchors]] = 0
    with (big.OUT / "counts.pkl").open("rb") as stream:
        frozen_counts = pickle.load(stream)
    freq_scores = np.broadcast_to([frozen_counts[w] for w in vocab], scores.shape)
    freq_mrr, _, _ = r0.metrics_from_order(r0.rank_rows(freq_scores, anchors), gold)
    return {
        "MRR10": float(mrr.mean()), "Hit10": float(hit.mean()), "Recall10": float(recall.mean()),
        "oov_anchors": int((~covered[anchors]).sum()), "oov_candidate_fraction": float((~covered).mean()),
        "oov_gold_fraction": sum(not covered[i] for targets in gold for i in targets) / sum(map(len, gold)),
        "frequency_MRR10": float(freq_mrr.mean()), "gain_MRR10": r0.cluster_bootstrap(mrr - freq_mrr, r0.clusters(panel)),
        "mrr_by_anchor": {item["anchor"]: float(mrr[i]) for i, item in enumerate(panel)},
    }


def main():
    from gensim import __version__
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec

    class Progress(CallbackAny2Vec):
        epoch = 0

        def on_epoch_end(self, model):
            self.epoch += 1
            print(f"epoch {self.epoch}/5 complete", flush=True)

    OUT.mkdir(exist_ok=True)
    result = OUT / "done.json"
    if result.exists():
        print(result.read_text(), flush=True)
        return
    corpus, manifest = build_corpus()
    print(json.dumps(manifest), flush=True)
    config = dict(vector_size=300, sg=1, hs=0, negative=5, ns_exponent=.75, window=5, shrink_windows=True,
                  min_count=5, sample=.001, alpha=.025, min_alpha=.0001, epochs=5, seed=17,
                  workers=min(6, max(1, (os.cpu_count() or 2) // 2)))
    config_path = OUT / "config.json"
    config_path.write_text(json.dumps({"gensim": __version__, **config}, indent=2))
    started = time.perf_counter()
    vectors_path = OUT / "word2vec300.npz"
    if vectors_path.exists():
        from gensim.models import KeyedVectors
        vectors = KeyedVectors(vector_size=300)
        with np.load(vectors_path, allow_pickle=False) as saved:
            vectors.add_vectors(saved["vocab"].tolist(), saved["vectors"])
        effective, seen = None, None
    else:
        model = Word2Vec(**config)
        model.build_vocab(corpus_file=str(corpus))
        effective, seen = model.train(corpus_file=str(corpus), total_examples=model.corpus_count,
                                      total_words=model.corpus_total_words, epochs=config["epochs"],
                                      callbacks=[Progress()])
        vectors = model.wv
        partial = vectors_path.with_suffix(".tmp.npz")
        np.savez(partial, vocab=np.asarray(vectors.index_to_key), vectors=vectors.vectors)
        partial.replace(vectors_path)
    metrics = {"config": config, "corpus": manifest, "effective_words": effective, "observed_words": seen,
               "train_vocabulary": len(vectors), "seconds_this_session": time.perf_counter() - started,
               **evaluate(vectors)}
    pending = result.with_suffix(".tmp")
    pending.write_text(json.dumps(metrics, indent=2))
    pending.replace(result)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
