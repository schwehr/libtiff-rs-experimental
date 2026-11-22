<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Reviewer Prompt: Test Coverage (`hydrogen-l-tf-xhigh`)

Audit the assigned task for >99.0% coverage and assertion quality:
1. Inspect `.agents/coverage_latest.json` and raw `llvm-cov` output confirming **>99.0%** line, region, and function coverage (plus branch coverage where emitted) on the task's crate(s) and workspace overall.
2. Verify fault-injection / error paths, C ABI tests, and `diff-harness` checks are genuinely exercised with strong assertions (no tautological assertions or test exclusions).
3. Emit strict JSON matching `.agents/reviews/SCHEMA.json` to `.agents/reviews/<TASK-ID>/coverage.json`. Any P0/P1/P2 finding requires `verdict = "FAIL"`.
