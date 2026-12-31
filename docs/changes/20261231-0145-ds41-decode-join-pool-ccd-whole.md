# ds41 decode: whole-expert L3-domain CPU pool dispatch and fixed decode CPU share 0.50 (DeepSeek41 defaults, env overrides kept)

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
Doc: domain / models/deepseek41.md - decode CPU expert pool and CPU/fetch split defaults
## What changed
- DeepSeek41 defaults (landing form; ExpertTierSpec defaults stay off / adaptive so every other model is unchanged;
  no flags.toml):
  - WHOLE-EXPERT L3-domain (CCD) dispatch is ON by default. The CPU expert pool pins workers to the host's L3
    domains and dispatches WHOLE experts per domain in start/finish decode batches of at least as many experts as
    domains; where it cannot apply, fewer than 2 L3 domains or a pinning failure logs one INFO line naming the
    reason, and fewer than 2 pool workers silently runs the striped pool; a batch with fewer experts than domains
    keeps the striped mode-8 path. Env `BASALT_EXP_POOL_CCD_WHOLE` is a force-switch: 0/off/false/no = off,
    1/true/yes/on = on, unset = on, anything else warns (one line per tier_spec call) and stays on.
  - The decode CPU share of the pinned-miss split is FIXED at 0.50 by default (bus share 0.50), bypassing the
    adaptive share learning and its [0.15, 0.95] clamp. Env `BASALT_EXP_DECODE_CPU_SHARE`: unset = 0.50; "adaptive"
    or "auto" = the old learned share (-1); a number = clamped to [0,1]; anything else warns (one line per
    tier_spec call) and stays 0.50.
- Engaged state logs one INFO line each (pool: `whole-expert L3 dispatch ON, <G> groups, workers <w0+w1…>`; tier:
  `decode CPU share fixed at 0.50 (bus share 0.50)`).
## Doc impact
DeepSeek41 model/operations docs: the decode CPU pool now dispatches whole experts per L3 domain by default and the
decode CPU/fetch split is fixed at CPU share 0.50 by default; both are overridable by env only
(`BASALT_EXP_POOL_CCD_WHOLE`, `BASALT_EXP_DECODE_CPU_SHARE`; no config flag / flags.toml entry). Other models are
unchanged (spec defaults off / adaptive).
## Before -> after
decode CPU pool splits every expert's rows across both CCDs and learns the bus share adaptively -> DeepSeek41
dispatches whole experts per L3 domain (where >=2 L3 domains) and fixes the decode CPU share at 0.50; env overrides
keep the old paths (`BASALT_EXP_POOL_CCD_WHOLE=0`, `BASALT_EXP_DECODE_CPU_SHARE=adaptive`).
## Measurements (2026-12-31 :18033 window, this box: RTX PRO 6000 + Ryzen 9950X3D, 90 GiB live config, N=8 harness,
homes 185/199/0; exe ctl v0.12.0 (a9f18f6f82) vs cand v0.12.0 (46b0906e0b))
- ABBA: CTL 63.09 -> CAND 58.56 ms verify mean (whole-expert + adaptive).
- Sweep (CPU share): S0 74.50 / S25 64.08 / S50 54.67 / S75 55.44 / adaptive 58.56 ms verify.
- Landing combo S50 vs CTL: verify 54.67 vs 63.09 = -13.3%; window total 59.32 vs 68.18 = -13.0%; tok/s/slot
  50.6 vs 48.2; B join 7.30 -> 6.36 ms.
- These are measurements on this box of the candidate exe with the env knobs; the default-ON + 0.50 default is a
  landing decision and was not itself re-measured as a default build.
## Limits
Default-ON applies to DeepSeek41 only and engages only on hosts with >=2 L3 domains and >=2 workers: fewer than 2
L3 domains or a pinning failure logs one INFO line; fewer than 2 pool workers silently runs the striped pool. CPU parity tests (pool_native_test whole-expert parity, tier_policy_test fixed-share policy) ran
green on the pre-default code at 78408b8db; the default/flag parsing itself was not rebuilt (QA stage 1 diff read
per ruling 4183). 2 MB hugepages not attempted - the RAM tier is CUDA host-NUMA VMM, a separate allocator change;
warming of the grouped pool is not wired for deepseek41 (it does not call warm_expert/warm_start today).
