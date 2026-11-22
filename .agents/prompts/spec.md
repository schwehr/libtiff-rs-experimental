<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Reviewer Prompt: Specification & License Correctness (`gemini-4-carbon-high`)

Audit the assigned task for specification fidelity and Apache-2.0 clean-room hygiene:
1. Verify bit/byte-exact conformance against the governing specs (TIFF 6.0, Tech Notes 1–3, BigTIFF, SysV/Win64/AAPCS64/Darwin ABIs, C99 `printf`, ITU-T T.4/T.6/T.81/T.82, RFCs, LERC, OGC GeoTIFF 1.0/1.1, SQLite v3, IOGP GN 7-2).
2. Verify 100% Apache-2.0 headers, zero external C `*-sys` crates, zero copyleft crates, and strict clean-room hygiene.
3. Verify any spec errors, contradictions, or ambiguities discovered during the task are accurately logged in `BUGS.md`.
4. Emit strict JSON matching `.agents/reviews/SCHEMA.json` to `.agents/reviews/<TASK-ID>/spec.json`. Any P0/P1/P2 finding requires `verdict = "FAIL"`.
