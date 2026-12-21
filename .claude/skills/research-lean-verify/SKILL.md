---
name: research-lean-verify
description: "Build, prove, repair or review a frozen Lean 4 theorem in the research workspace. Use for Lake and Mathlib readiness, theorem-state iteration, sorry removal, proof refactoring and local axiom audits."
---

# Prove and verify research theorems in Lean

Source provenance and review: [REFERENCES.md](../research-math-audit/REFERENCES.md).

1. Locate the target Lake root, `lean-toolchain`, Lake configuration, manifest and target imports. Verify `lean --version` and `lake --version` from that root. Distinguish a working Lean core from a working pinned Mathlib import. Reuse existing pins and cached dependencies. If Lean or the intended root is absent, report the missing prerequisite and keep any draft unverified.
2. Freeze the exact declaration and its intended mathematical meaning. Preserve its type and imports unless the task warrants a reviewed change. If the goal is false or mistranslated, capture the counterexample or mismatch and return it to `research-lean-formalize`.
3. Inspect the first relevant diagnostic or current goal. Search existing lemmas with local Mathlib, Lean goal tools (for example `exact?` or `apply?`) or an already available LSP. Try the hard obligation early. Work in small rounds, rebuilding the affected module after meaningful changes. Keep a short record of failed routes. If a route stalls, isolate a precise lemma or give the smallest reproducible unsolved goal.
4. Use the project's validation command. Otherwise use `lake env lean <file>` when imports are already built or `lake build <Module>` for the relevant target. Run the applicable downstream targets for changes to shared definitions. Preserve successful checks when simplifying a proof.
5. Review the source-to-statement match and inspect the affected declarations and dependencies for placeholders or unexpected axioms. Use `#print axioms Qualified.name` in a disposable probe that imports the built module. Investigate `sorryAx`, project axioms and any unexpected trust assumptions against the project's policy. A passing build with placeholders is a draft. Never close a proof by moving the goal to a premise or adding an axiom.

## Verification discipline

- Keep a record of the project root, Git revision or dirty state, Lean toolchain and Mathlib revision, commands, exit codes and complete relevant diagnostics. A `lean --version` success alone is not Mathlib readiness. Use the project's pinned toolchain and manifest; do not silently update them or download dependencies when offline. Report setup as blocked if prerequisites cannot be obtained.
- `lake env lean <file>` can check source without updating the module's `.olean`. Before a separate probe imports that module, build the final target with `lake build <Module>` (or explicitly produce and use a fresh matching artifact); confirm the probe resolves that artifact. Record final source/definition hashes and rerun affected downstream checks after edits. If fresh artifacts or any requested theorem's axiom audit cannot be checked, report that check as blocked rather than relying on stale output.
- Review the elaborated theorem type and dependencies, not just text matching: check `#print`/`#check` as appropriate and audit each requested theorem with `#print axioms`. Review changes to meaning-carrying definitions, typeclass instances and imports as well as the visible declaration. Classify standard dependencies such as `Classical.choice`, `propext` and `Quot.sound` according to the project's trust policy; their presence is not the same as `sorryAx`. Flag custom axioms, unsafe or externally trusted mechanisms and unreviewed imported assumptions rather than calling them proved. A text search for `sorry` complements but does not replace the transitive axiom check.
- Native evaluation can add compiler trust; identify it separately using the actual axiom output for the pinned Lean version, since axiom names vary by release. Consult the [Lean proof-validation reference](https://lean-lang.org/doc/reference/latest/ValidatingProofs/) for higher-assurance checks when needed; do not assume optional checkers are installed.
- If a custom or native trust dependency lacks an applicable project policy, record it as an unresolved trust issue; do not silently accept it or classify it as `sorryAx`. Audit every requested target separately, and report any unavailable check as blocked.
- Classify outcome separately: unelaborated draft; elaborated with placeholders; build passed with unresolved trust issue; kernel-checked theorem under reported assumptions; or blocked. A clean build does not prove that the statement expresses the user's intended claim. Recheck the source-to-statement audit and any changed downstream targets after refactoring.
- Proof search is bounded by the task's time and compute; avoid repeating failing tactics without new evidence. If blocked, preserve the frozen statement and return the exact goal, diagnostics, what was tried, and a small next step. Draft placeholders may be used while working but must remain clearly labeled and excluded from a completed-proof claim.

Report the exact declaration, command, toolchain, build status, axiom audit and remaining obligations. A Lean proof supports the encoded theorem under its assumptions. Use the experiment's own tests for implementation parity, sampler behavior and physical execution.

For repeatable handoff use the compact [verification record](VERIFICATION_RECORD.md) when a proof or experiment decision needs to be saved.
