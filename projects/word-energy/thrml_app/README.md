# Word2Energy v1 · THRML Studio

Open **Open Word2Energy.cmd** on Windows or run `python -B launch.py` with the project environment. The launcher opens [the local server](http://127.0.0.1:8917/) once the model passes its startup check. It reuses a running instance. For a foreground server without launching a browser, run `python -B app.py`. Use Ctrl+C in its terminal to stop it.

The app serves only the local machine. No login, GPU, cloud account or network download is needed in the original environment. If moving the app, copy the **whole folder including model weights and vocabulary**, then install `requirements.txt` in a compatible Python 3.13 environment. The weights and vocabulary are excluded from Git. The server verifies both against the SHA-256 values in `model/config.json`. The 809 MB index is not used.

## Explore

A single word starts a full scan after a short pause. Stop cancels the stream. Early neighbours are provisional. Wait for **FINAL** to see all 149,999 eligible candidates. Click a result or enter another word under the plot to compare two landscapes without a full scan. Drag the plot to rotate it and change modules to inspect all 21 blocks.

The surface height is estimated −log P for the 64 visible states of one block. Each horizontal axis orders three spins by Gray code. All blocks and both independent spins contribute to the ranking. Distance is the negative log of the product of Bhattacharyya overlaps. Smaller distances indicate more similar distributions. A neighbour can be an associated word or name rather than a synonym.

## Inference

The v1 checkpoint was trained classically. Each search uses CPU THRML block Gibbs with 128 visible spins, 21 selectors, 126 couplings, β = 1, 8 warm-up sweeps, 32 samples, one chain, batch size 512 and seed 1818 folded by vocabulary ID. Python estimates each selector marginal from the sampled leaves and evaluates conditional state probabilities analytically. The host compares and ranks the distributions. The server keeps weights and compiled functions in memory, discarding candidate probabilities after each batch except for the current best ten and the query. These are simulator measurements, with no physical Z1 execution.

## API

- `GET /api/health` reports model, device, sampling settings and startup fixture error.
- `POST /api/search` takes `{"word":"king"}` and streams newline-delimited JSON. Only the record with `finished=true` is final.
- `POST /api/compare` takes `{"word":"king","other":"queen"}` and returns two sampled landscapes and their distance.
- `python -B check_app.py` tests the running server, including an entire king scan. When the previous benchmark file is present, it checks all ten ranks and scores.

