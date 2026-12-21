# Word2Energy v1 untuk Hugging Face

Folder `word2energy-v1` mengandungi 13 fail yang akan dimuat naik. Hanya fail dalam senarai yang ditetapkan dalam `publish_private.py` dibenarkan. Skrip akan memeriksa `SHA256SUMS`, fail weights, vocab dan model card. Folder aplikasi, persekitaran ujian, cache dan skrip untuk upload kekal di laptop.

## Uji sendiri di Windows

Buka PowerShell dalam folder ini. Persekitaran Python projek asal sudah ada THRML.

```powershell
..\.venv\Scripts\python.exe -B word2energy-v1\w2e.py verify
..\.venv\Scripts\python.exe -B word2energy-v1\w2e.py compare king queen
..\.venv\Scripts\python.exe -B word2energy-v1\w2e.py nearest king --top 10
```

Baca [model card](word2energy-v1/README.md) untuk arahan pemasangan dari awal. Nilai distance yang lebih kecil bermaksud taburan lebih rapat. Keputusan jiran boleh merangkumi nama orang dan perkataan berkaitan.

## Hantar ke Hub

1. Pastikan akaun peribadi yang betul dengan `hf auth whoami`. Jika belum login, gunakan `hf auth login`. Lengkapkan pengesahan dalam pelayar atau terminal tempatan. Jangan tampal token dalam perbualan atau fail projek.
2. Klik dua kali **Publish private.cmd** dan taip nama penuh repo `<akaun>/word2energy-v1`. Pelancar berhenti jika akaun tidak sepadan, repo public atau sudah mengandungi fail berbeza.
3. Tunggu mesej `Verified private model` bersama URL dan commit SHA. Jika sambungan terputus, buka semula pelancar. Skrip menyemak kandungan yang telah ada sebelum membuat apa-apa perubahan.

Untuk semak pakej tanpa menghantar data, jalankan `python -B publish_private.py --check`. Untuk menghantar selepas login, jalankan `python -B publish_private.py --publish OWNER/word2energy-v1` dengan menggantikan OWNER dengan nama akaun. Akaun mesti mempunyai kebenaran membuat dan menulis repo peribadi. Lesen untuk edaran terbuka masih belum ditetapkan.


## Word2Energy v2 and v3

The unary Ising releases use SafeTensors checkpoints and a teacher-free exact CPU inference CLI. The model cards describe the research scope, source attribution and simulator checks. The compiled graph is degree zero on an ideal lattice. Physical-device execution remains unverified.

| Release | Historical MRR@10 | Checkpoint |
|---|---:|---|
| [v2](https://huggingface.co/nel020513/word2energy-v2) | 0.18272 | `model-wide.safetensors` |
| [v2](https://huggingface.co/nel020513/word2energy-v2) | 0.20079 | `model.safetensors` |
| [v3](https://huggingface.co/nel020513/word2energy-v3) | 0.28553 | `model.safetensors` |

![Measured historical development MRR@10](benchmark.png)

[Source values, payload calculations and research note filenames](benchmark.csv). The chart uses the stored inference weight/vector payload in MiB on a logarithmic axis. These are point estimates on a reused 60-anchor development panel, with differing training sources and vocabulary coverage. Google News Word2Vec has 52.7% candidate OOV. Qwen is the external distillation teacher.

- [v2 model card](word2energy-v2/README.md) and [configuration](word2energy-v2/config.json)
- [v3 model card](word2energy-v3/README.md) and [configuration](word2energy-v3/config.json)

Model binaries are distributed via Hugging Face. SHA-256 manifests in each release folder identify the exact published files.

