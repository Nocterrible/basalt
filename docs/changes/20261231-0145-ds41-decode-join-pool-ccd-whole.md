# ds41 decode: whole-expert L3-domain CPU pool dispatch and fixed decode CPU share (two default-off env knobs)

date: 2026-12-31
project: basalt
wave: ds41-decode-join
base_sha: c3500f696084c8be19189a17c2cd0c7ef59e65a9
ledger: none (why: solver rows 4330/4331 - decode CPU-pool join wait 9.39 ms/window at N=8, 17% of 55.74 ms)
files:
  - include/basalt/kernels/cpu/pool.hpp
  - src/kernels/cpu/pool.cpp
  - include/basalt/core/expert_tier_spec.hpp
  - include/basalt/core/expert_tier.hpp
  - include/basalt/core/tier_policy.hpp
  - src/core/expert_tier.cpp
  - src/core/expert_tier_cpu.cpp
  - src/core/expert_tier_fetch.cpp
  - src/core/tier_reports.cpp
  - src/models/deepseek41/model.cpp
  - tests/kernels/cpu/pool_native_test.cpp
  - tests/kernels/cpu/pool_native_trellis.inc
  - tests/core/tier_policy_test.cpp
Doc: domain / models/deepseek41.md - decode CPU expert pool and CPU/fetch split env knobs
## What changed
- New env knob `BASALT_EXP_POOL_CCD_WHOLE` (1/true/on; unset or anything else = off): DeepSeek41's CPU expert pool
  pins workers to the host's L3 domains (CCDs) and dispatches WHOLE experts per domain in start/finish decode batches
  of at least as many experts as domains; a batch with fewer experts than domains keeps the striped mode-8 path.
- New env knob `BASALT_EXP_DECODE_CPU_SHARE=F` (0..1): freezes the decode pinned-miss CPU/fetch split at CPU share F
  (bus share B = 1 - F), bypassing the adaptive share learning and its [0.15, 0.95] clamp; unset = adaptive as today.
- Both default off: unset env runs today's code path with no new log line and no new state.
- Engaged knobs log one INFO line each (pool: engaged groups and workers per group; tier: fixed F and bus share B).
## Doc impact
DeepSeek41 operations/model docs should list the two experimental, default-off env knobs and the measured reason
(CPU-pool join wait dominates decode at width; whole-expert CCD dispatch targets CPU-expert read bandwidth, and the
fixed CPU share is the sweep lever to move work from the exposed join to the hidden fetch leg). Both are opt-in
experiments, not supported defaults; no config flag or flags.toml entry exists for them.
## Before -> after
decode CPU pool splits every expert's rows across all workers of both CCDs and learns the bus share adaptively ->
two opt-in env knobs: whole experts whole per CCD and a frozen decode CPU/fetch share; unset unchanged.
## Limits
Experimental and default off; to be measured via CPU tests (pool_native_test parity, tier_policy_test policy) once
the build gap opens. No decode speedup measured yet (config-only sweep arms follow); no hugepage RAM-tier allocator change; warming of
the grouped pool is not wired for deepseek41 (it does not call warm_expert/warm_start today).
