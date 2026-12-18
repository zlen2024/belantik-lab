# Plan A — freeze and fixture

Approved roadmap notes/plan.md, Astra 6.3 HIGH 9.6/10, after rounds 7.3, 9.2, 9.6. User target beat MRR .18157, stretch .50 and Hit@10 55/60.

[Ukur] Before Modal, CPU fixture `JAX_PLATFORMS=cpu .venv/Scripts/python.exe scripts/w2e_plan_a_fixture.py` completed exit 0. D128 exact score/gradient maximum error 1.33e-15, D256 1.08e-14. Zero-coupling parity 8.33e-16 and 2.00e-15. D128 existing v1 score parity 0. Repeated-token scatter error tied128 2.22e-16, untied128 1.78e-15, tied256 2.22e-16.

Run freeze seed17, fresh fields, A0 tied128/A1 untied128/A2 tied256, 65,536,000 positives each, batch2048, five passes, SGD .08 → .02, fixed 5 negatives, full-corpus pool randomization. Prepare and SHA-check whole five-pass manifest before any training. Parameter initializing Q/K copies identical for A0/A1. Exact evaluator first. Save engineering 4.19M, pass1 13.1072M and final 65.536M. No MRR pruning before final. Remote CPU inference receives only anchor IDs, after all training jobs finish, and returns top10 IDs. All gold labels and metrics remain local. No physical hardware, no final new panel.

[Ukur] Initial app ap-Vt6JwQDGnhBRaW1IEoXCA9 exited before creating a training function due to Modal image configuration applying `.env()` after `.add_local_*`. Corrected image build order, with no model, data, evaluation or training protocol change; retried under the infrastructure allowance.
