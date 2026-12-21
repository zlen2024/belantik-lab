# Publication scope and preservation audit

Remote: existing repository `zlen2024/belantik-lab`. Research history is preserved on `sense-mechanism-gate`; the existing `main` branch stays at its prior state until separately reviewed.

- New publication includes source, research protocols, critic reviews, Lean proof source, report/manuscript source, selected experiment summaries, MLflow scalar exports, and the dated user-visible transcript.
- Large weights, training arrays, downloaded corpora, raw logs, database binary, generated media, vendor reference cache, environment caches and local backups are kept outside Git. The dated backup manifest records their original locations and verified hashes.
- Git history inspection from `origin/main` to the pre-archive HEAD found no blobs at or above 100 MB and no matches to the tested credential patterns or the account email. Original historical commits are deliberately retained; some earlier research files contain workstation-path references (32 unique historical paths/files). New prompts and the transcript were made portable or redacted. The pattern scan is limited and does not prove the absence of every possible sensitive string.
- The MLflow CSVs contain run metadata and latest scalar metrics only. The full local database and detailed tracked artifacts remain in the verified local backup.
- The private transcript includes accessible user-visible messages only and stays local. Public chat excludes tool output, system/developer context, hidden reasoning and binary attachments. The conversation is snapshotted before final push verification.

No Hugging Face upload or physical hardware access is part of this archive operation. The backup is local until copied to another physical device.
