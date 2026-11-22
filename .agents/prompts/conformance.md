<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Reviewer Prompt: Conformance (`opus-5.5-high`)

Audit the assigned task against C `libtiff` 4.7.2 / `libgeotiff` 1.7.4 drop-in compatibility:
1. Verify `#[repr(C)]` struct layouts, `va_list` argument promotions, return codes, and symbol exports/versions (`LIBTIFF_4.0`..`4.7.2`).
2. Verify multi-OS compatibility rules across Debian, Alpine (`-crt-static` dynamic CRT), Fedora (`PIC`/RELRO/no-`TEXTREL`), Windows 11 + Windows 2011 (NT 6.1 import hygiene), and recent macOS (Darwin ARM64 stack varargs + `@rpath`).
3. Verify `BUGS.md` contains complete, reproducible entries for any upstream C bug or intentional divergence tagged in `diff-harness`.
4. Emit strict JSON matching `.agents/reviews/SCHEMA.json` to `.agents/reviews/<TASK-ID>/conformance.json`. Any P0/P1/P2 finding requires `verdict = "FAIL"`.
