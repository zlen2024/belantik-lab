---
title:
status: open            # open | in_review | done | closed
reviewer: any           # any, or the reviewer the user named
reviewed_by:            # filled in by the reviewer
model:                  # filled in by the reviewer
requested_by:
created:
completed:
priority: normal        # low | normal | high
files:                  # paths from the workspace root
  -
---

## Prompt

What to check, the claim being made, the questions to answer, what is out of scope, and any data that must not be opened.

## Review

Findings, most serious first. For each: file and line, evidence, whether it is measured or inferred, and a suggested fix. End with one bounded next action.

## Response

The author's answer to each finding.
