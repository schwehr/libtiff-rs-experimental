<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Reviewer Prompt: Performance (`fable-5.2-xhigh`)

Audit the assigned task for throughput, memory efficiency, and vectorization:
1. Inspect hot loops (`tiff-simd`, predictors, bit packing, varargs trampolines, codec loops) for zero unnecessary heap allocations and minimal branching.
2. Verify SIMD feature dispatch (AVX2/SSE4.1/NEON) and aligned/unaligned tail handling.
3. Flag any algorithmic `O(N^2)` pattern or measurable regression >10% relative to C `libtiff` / `libgeotiff`.
4. Emit strict JSON matching `.agents/reviews/SCHEMA.json` to `.agents/reviews/<TASK-ID>/performance.json`. Any P0/P1/P2 finding requires `verdict = "FAIL"`.
