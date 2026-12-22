# Word2Energy v3 — 225-spin hardware sampling example

## Purpose

This package provides a concrete first experiment for a 250-MTJ probabilistic Ising machine. It contains two real, trained Word2Energy v3 field vectors for **music** and **musical** and a reproducible classical reference. Each 900-spin vector is divided into four independent blocks of 225 spins. Any one block can be tested separately. All four blocks are needed to reconstruct the full 900-spin model.

## Model and parameters

For spin states `s_i ∈ {-1,+1}`, our dimensionless energy and distribution are

    E(s) = - sum_i h_i s_i
    p(s) = exp(-E(s)) / Z     with beta = 1
    J_ij = 0 for every pair

`instance.json` contains `fields.music`, `fields.musical` and `blocks`. Index ranges are zero-based and half-open. Configure the requested block with its 225 fields. The remaining 25 devices on a 250-device system must be isolated or otherwise handled by the backend without changing the target 225-spin marginal. This needs backend-specific confirmation.

For our convention, each exact marginal is `P(s_i=+1) = (1+tanh(h_i))/2`. The alternative logistic form is `sigmoid(2 h_i)`. Devices using bits `{0,1}`, an opposite energy sign, or a different effective temperature may require a conversion or calibration. The fields are dimensionless and may be positive or negative. Ask the device team how they map to controls, whether they can set couplings to zero, and what precision and sample readout are available.

## Suggested first measurement

1. Program the `music` fields for block 0 (indices 0–224).
2. Collect repeated full 225-spin state vectors at fixed settings after the device's appropriate warm-up.
3. For each spin, compare the observed fraction of `+1` states with `exact_p_plus` for that word and index in `marginals.csv`.
4. Record the raw state vectors, mapping between device indices and requested indices, bias conversion, timing, update schedule, calibration and any readout preprocessing.
5. Repeat on `musical` and remaining blocks if useful.

The included Monte Carlo columns are independently generated *classical software samples*. Their standard errors assume independent draws. Device samples may be temporally or spatially correlated, so uncertainty for hardware needs an appropriate dependence-aware analysis. At 10,000 independent samples per setting, per-spin standard error is approximately 0.005 near probability 0.5. A larger number of samples or device-specific calibration may be necessary because many trained field values are small.

## Reference results

`reference_results.json` includes exact log-partition functions, per-block and full-vector pair scores, and classical Monte Carlo summary statistics. `marginals.csv` contains exact and simulated per-spin probabilities for both words.

The exact full-vector log Bhattacharyya overlap is **-0.00520279525563**. The corresponding coefficient is **0.994810715842**. The sum of the four exact block log-overlaps agrees with the full-vector value within **2.85e-14** numerical round-off. Block decomposition is exact here because the spins are independent. This score is not a probability that two words are synonyms.

To recompute everything with Python 3.9 or later and no third-party packages:

    python reference.py

The script overwrites `marginals.csv` and `reference_results.json` deterministically. It uses a seeded classical independent Bernoulli generator with 10,000 draws per spin. It does not reproduce a physical hardware run. Results can vary at the last floating-point digits on different Python/platform versions.

## Scope and provenance

- Source model: https://huggingface.co/nel020513/word2energy-v3
- Source checkpoint: `experiments/w2e/qwen_distill_v1/selected.npz`, SHA-256 `e5c727a12ccd97037ecdff7c8e80d87b361878564f251f6845d2332d3045a9fc`.
- The 1,800 field values are exact float32 checkpoint values represented as JSON numbers. Word IDs are included in `instance.json`.
- Classical optimizer trained the model. This package uses analytical calculations and classical random sampling. No MTJ, Z1 or other physical chip was used to obtain these results.
- Independent spin marginal accuracy is a first hardware-validation test. It does not by itself validate pair-overlap estimation from device samples, full-vocabulary retrieval, physical speed, energy use, or complete v3 deployment. Sampling-based overlap estimation can be designed after device capabilities and calibration are known.
- The prototype's source data and model provenance are documented in the public v3 model card. No additional license is asserted here.
