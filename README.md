# Research workspace

An experimental workspace for energy-based models and thermodynamic computing. Agents should read [AGENT.md](AGENT.md) before working here.

The THRML agent skill is pinned as an Extropic submodule. After cloning, run `git submodule update --init --recursive` to make `.agents/skills/thrml/` available to agents.

- [Word Energy](projects/word-energy/README.md): active research on the Ising/Z1 design, with a Gaussian baseline and review history.
- [Spring Compression](projects/spring-compression/README.md): a second active experiment. Its original copy remains temporarily at `research/spring_compression`; it is not in the legacy archive.
- [Workspace migration plan](RESEARCH_WORKSPACE_MIGRATION_PLAN.md) and [review record](research_workspace_planning/reviews/REVIEW_LOG.md).
- [Local archive](archives/README.md): verified copies of legacy projects. Originals remain in place until an off-device backup and a separate cleanup decision are verified.

The existing small safety ZIP contains the two Word Energy plans and skills, not all experiments or videos. It still needs to be copied to another drive and tested; a complete off-device backup has not yet been verified. Datasets, checkpoints, videos, raw archive copies and secrets are excluded from Git by default.
