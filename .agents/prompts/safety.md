<!-- Copyright 2026 Google LLC
     SPDX-License-Identifier: Apache-2.0 -->

# Reviewer Prompt: Safety (`gemini-4-neon-xhigh`)

Audit the assigned task for memory, FFI, integer, and security safety:
1. Verify pure-Rust computational crates enforce `#![forbid(unsafe_code)]`.
2. Audit every `unsafe` block and `naked_asm!` routine for valid `// SAFETY:` proofs, 16-byte stack alignment, register/bounds checks, and PIC/NX-stack compliance.
3. Verify integer overflow checks, `max_single_mem_alloc` / `max_cumulated_mem_alloc` / compression-bomb limits, `%n` format rejection, and `catch_unwind` FFI firewalls.
4. Emit strict JSON matching `.agents/reviews/SCHEMA.json` to `.agents/reviews/<TASK-ID>/safety.json`. Any P0/P1/P2 finding requires `verdict = "FAIL"`.
