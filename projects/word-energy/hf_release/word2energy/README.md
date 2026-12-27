---
language: en
tags:
- word-embedding
- energy-based-model
- ising
- thrml
- safetensors
datasets:
- Salesforce/wikitext
---

# Word2Energy

Word embeddings for 5,000 English words, **trained from random numbers with samples of coupled spins**. The task is the one used by Word2Vec, skip-gram with negative sampling (SGNS): decide whether a pair of words is real or random. Here a sparse Ising model answers the question, and the learning signal is counted from its spin samples.

No pretrained vectors or teacher model were used. Sampling was done in the [THRML](https://github.com/extropic-ai/thrml) simulator. **Nothing was run on a physical chip.**

This is a research model. On every measure below, Word2Vec trained on the same pairs has a higher average score. For practical use, choose Word2Vec or a newer embedding.

## Quick start

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py pair music song
python w2e.py sample music song
```

```python
from w2e import Word2Energy
m = Word2Energy()
m["music"]                    # 48-number embedding
m.nearest("music", 5)
m.compare("music", "song")
m.pair("music", "song")       # P(real pair), exact formula
m.sample("music", "song")     # the same, per hub, from spin samples
```

`sample` is a small NumPy sampler for demonstration. It is separate from the THRML code used in training.

## How it works

- Each word has 48 trained numbers as a word and 48 as a context. Each number is the field (bias) of one spin.
- Every three dimensions form a **wheel** around a hub spin. The hub means "real" (+1) or "random" (−1), and it switches the coupling between the two words' spins on or off.
- The 16 wheels are linked in a chain, so the hubs share evidence through the spins.
- Training compares spin counts when the hubs are held at +1 and at −1. Without the coupling between the two words, nothing is learned (see the control below).

| Property | Value |
|---|---|
| Trained parameters | 480,000 integers (1.92 MB) |
| Spins, couplings per word pair | 271, 414 |
| Most couplings on one spin | 8 |
| Trained part | fields only; couplings are fixed and shared by all words |

`graph.json` lists every spin and coupling, with positions on an ideal Extropic Z1 grid. The placement was checked for geometry only, not for precision, coupling range or behaviour on a device.

## Results

The published weights are seed 0. Seed 0 was chosen as the first seed, not as the best one. The tables give the mean of three seeds, with seed 0 in brackets.

**Training task on 300 unseen articles.** Gain is AUC − 0.5: how much better than chance the model ranks a real context word above a random one. The pass criteria were frozen and the articles were scored once.

| Model | Gain |
|---|---:|
| Word2Vec, same pairs and size | .0981 |
| Same spin model, exact gradient | .0913 |
| **Word2Energy, spin samples** | **.0850 (.0852)** |
| Without the links between wheels, spin samples | .0579 |
| Coupling removed (one seed) | .0006 |

Word2Energy keeps 87% of the Word2Vec gain (95% interval 86–88%). In a later one-seed check, letting the computer average the unlinked wheels recovered about 73% of what the links add, so the links are useful but not the only way.

**Word similarity.** Spearman correlation after removing the effect of word frequency.

| Measure (pairs covered) | Word2Vec | Word2Energy |
|---|---:|---:|
| Similar use in other articles (12.5 million) | .692 | .674 (.674) |
| MEN, relatedness (899) | .539 | .508 (.518) |
| WordSim-353 (178) | .492 | .405 (.426) |
| SimLex-999, strict similarity (398) | .182 | .176 (.186) |

These use the covered subset of each set and a frequency correction, so they are not comparable with published scores. The SimLex-999 difference is not conclusive.

## Limitations

- **Small vocabulary, uneven neighbours.** `music`, `team` and `red` have sensible neighbours; `car`, `money` and `happy` do not.
- **One meaning per word.** The sentence is not used.
- **A conventional computer still does part of the work.** During training it chose the pairs, wrote the fields, stored the table and added the counts. The similarity scores and `pair` use exact formulas, not samples.
- **No speed or energy claim.** Neither was measured.
- **Text bias.** The model reflects Wikipedia articles and may repeat their biases.

## Training data

12,000 articles from [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (Wikipedia text under CC BY-SA; see the dataset page): 4.8 million real pairs, five random pairs for each, window of five words. The rating sets and the training text are not included here. No separate licence is asserted for the weights.

## Files

| File | Contents |
|---|---|
| `model.safetensors` | `word_fields`, `context_fields`: int32, 5,000 × 48; multiply by 2⁻¹⁴ |
| `vocab.json` | words, most frequent first |
| `graph.json` | spins, couplings and ideal Z1 positions |
| `config.json` | constants and training settings |
| `w2e.py` | loader and command line |
