# ds41: drop the chunk-1 Engram prefetch family from #5583 (head 74dc2553c)
date: 2027-01-02
project: basalt
wave: engram-isolation
base_sha: 74dc2553cb630c3abae8c364823f4523e490bfe1
ledger: none
files:
  - src/models/deepseek41/prefill.cpp
  - src/models/deepseek41/prefill.hpp
  - src/models/deepseek41/prefill_impl_lifecycle.inc
  - src/models/deepseek41/prefill_internal.hpp
  - src/models/deepseek41/session_internal.hpp
  - src/models/deepseek41/session_prompt.cpp
Doc: FEATURES / Engram prompt pipe
## What changed
- The prompt path no longer issues chunk-1 Engram row reads before opening the prompt workspace: the prefetch block (engram_T / want_first_reads / FirstReadsGuard / issue_engram_reads call), the adopt block (`adopt_ahead`), and the `drain_engram_reads(m_, first_reads_)` calls in end_prompt and prompt_failed are removed; the `first_reads_` field and the `prefill_internal.hpp` include in session_internal.hpp are removed.
- `Prefill::run()` at pos0 == 0 cancels ahead unconditionally again (the `ahead_.pos0 != 0` gate is gone); `finish_reads` is back to the inline loop that collects open tickets and clears `open`; `ahead_seeded_` is removed from prefill.cpp and cancel_ahead.
- The `adopt_ahead` virtual and the `prefill_detail::EngramReads` forward declaration are removed from prefill.hpp; the adopt_ahead override and ahead_seeded_ reset are removed from prefill_impl_lifecycle.inc; the `issue_engram_reads` / `drain_engram_reads` declarations, the DsModel forward declaration in prefill_internal.hpp, and both definitions (with their `namespace prefill_detail` block) in prefill.cpp are removed.
- Head commits 5-12 are kept untouched: StageWorker staging, GPU MXFP8 dequant, type-43 staging, later staging fixes and docs.
## Doc impact
docs/models/deepseek41.md's "Engram prompt pipe" bullet describes the chunk-1 prefetch-and-adopt that this change removes; the prompt path now issues the first chunk's Engram reads in the chunk loop, while the next Engram layer's rows still stage on the worker thread beside the chunk's layer submission.
## Before -> after
The prompt path issued first-chunk Engram row reads ahead of opening the prompt workspace and adopted them when pos0/T/hash matched -> first-chunk Engram reads issue inside the chunk loop when chunk() runs; pos0 == 0 always cancels any ahead_ reads first.
## Limits
No compile, build or GPU bench run in this lane (drop-only arm); the expected effect is the undo of the family's measured prefill dip (A->P1 pp8192 -3.06 %, pp32768 -0.98 %, pp131072 -0.38 %); the mechanism is a reading-only hypothesis, not instrumented.
