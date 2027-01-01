# ds41 decode join landing REVERTED (seat stack, wave ds41-beside-fix-seat)
date: 2026-12-31
project: models-tranche
wave: ds41-beside-fix-seat
base_sha: 01c4c4c5f3c5ae03d549ba5903aa9ccafa06f350
ledger: 4547 4548
files:
  - docs/changes/20261231-0145-ds41-decode-join-pool-ccd-whole.md
  - include/basalt/core/expert_tier.hpp
  - include/basalt/core/expert_tier_spec.hpp
  - include/basalt/core/tier_policy.hpp
  - include/basalt/kernels/cpu/pool.hpp
  - src/core/expert_tier.cpp
  - src/core/expert_tier_cpu.cpp
  - src/core/expert_tier_fetch.cpp
  - src/core/tier_reports.cpp
  - src/kernels/cpu/pool.cpp
  - src/models/deepseek41/model.cpp
  - tests/core/tier_policy_test.cpp
  - tests/kernels/cpu/pool_native_test.cpp
  - tests/kernels/cpu/pool_native_trellis.inc
  - docs/changes/20261231-1854-ds41-decode-join-revert.md
Doc: FEATURES / decode-join
## What changed
- Reverts the join landing merge f3d89c540 (wave/ds41-decode-join: whole-expert L3-domain CPU-pool dispatch default-on via BASALT_EXP_POOL_CCD_WHOLE, fixed decode CPU share 0.50 via BASALT_EXP_DECODE_CPU_SHARE, DS4.1 defaults 837ce128c) and the test-only adaptation 16c926eef on the fork seat stack.
- tests/core/tier_policy_test.cpp conflict resolved to the pre-join file 3b6c424e2 (f3d89c540's first parent; keeps upstream main's 13061b85c lone-miss gate, drops join's fixed-share block and 16c926eef's adaptation).
## Before -> after
- DS4.1 decode: join's whole-expert L3 dispatch + fixed 0.50 CPU share -> pre-join striped CPU pool + adaptive share.
## Limits
- Join code/notes removed from the seat stack; the wave/ds41-decode-join branch keeps the change for a later re-land.
