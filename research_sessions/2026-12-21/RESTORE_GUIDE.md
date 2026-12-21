# Restore guide

1. Clone the GitHub repository and checkout the research branch `sense-mechanism-gate`.
2. Locate the local backup directory `_research_backup_2026-12-21/` on the original workstation or its copied storage. Its `manifest.json` records every verified file, original relative path, byte count and SHA-256.
3. Restore selected entries from `files/<relative-path>` to the same repository-relative path. Confirm SHA-256 against the manifest first. The backup contains a consistent SQLite snapshot at `files/projects/word-energy/tracking/mlflow.db`. Restore when the tracking UI/service is stopped.
4. To load the current primary checkpoint, restore `projects/word-energy/experiments/w2e/wikilex_v1/exact_selected.npz` and the corresponding vocabulary; verify the checksum in [ARTIFACT_MANIFEST.json](ARTIFACT_MANIFEST.json). Model-specific scripts and published config remain in the source tree.
5. Recreate the development environment from the project dependency files, rather than transferring virtual environments. Data source and license manifests are included where available. Keep protected split access restrictions during recovery and future evaluation.
6. The private user-visible chat transcript, full local backup manifest and private audit evidence remain in the backup directory. No raw hidden assistant reasoning, full tool transcript or binary chat attachment was exported.

The new backup is on the local disk; a separate off-device copy has not been verified. Older archive backups remain untouched. Large files are represented in Git by checksums and paths, not by duplicate binary content.
