# DS4.1 beside short-read path shipped default-ON (BASALT_DS41_BESIDE=0 disables) + beside_phase_ stale-2 timeout race fix
date: 2026-12-31
project: models-tranche
wave: ds41-beside-seat
reanchored: wave ds41-beside-fix-seat (fork seat 01c4c4c5f - join - desync + D1 patch)
base_sha: 01c4c4c5f3c5ae03d549ba5903aa9ccafa06f350
ledger: 4460 4462
files:
  - include/basalt/core/beside_freeze.hpp
  - include/basalt/core/expert_tier.hpp
  - include/basalt/model/adapter.hpp
  - src/core/expert_tier_cpu.cpp
  - src/core/expert_tier_fetch.cpp
  - src/core/expert_tier_lookup.cpp
  - src/core/expert_tier_promo_stage.cpp
  - src/models/deepseek41/adapter.cpp
  - src/models/deepseek41/prefill.cpp
  - src/models/deepseek41/prefill.hpp
  - src/models/deepseek41/prefill_ffn.cpp
  - src/models/deepseek41/prefill_ffn.hpp
  - src/models/deepseek41/prefill_ffn_internal.hpp
  - src/models/deepseek41/prefill_ffn_stq.cpp
  - src/models/deepseek41/session.cpp
  - src/models/deepseek41/session_internal.hpp
  - src/models/deepseek41/session_prompt.cpp
  - src/program/serve/session_request_read.cpp
  - docs/changes/20261231-1320-ds41-beside-default-on.md
Doc: FEATURES / beside-prefill
## What changed
- DS4.1 short single-card text reads now run their prompt chunk beside other slots' decode windows by default (previously off / between-rounds only).
- Disable switch: BASALT_DS41_BESIDE=0 turns the beside short-read path off; the enable/disable decision is logged once at attach ("beside: ON by default ..." / "beside: OFF ...").
- Shipped gates replace the probe's BASALT_EXP_DS41_BESIDE=1 default-OFF gate; bench knobs BASALT_EXP_DS41_BESIDE_SHARE=0 (share off) and BASALT_EXP_DS41_BESIDE_FREEZE=1 (B0_frozen latch) are unchanged.
- Fixed the beside_phase_ stale-2 timeout race: the serving thread publishes "armed" (2) only via CAS 3->2 after settle_tier(); a worker timeout CAS-clears 1/3->0 and returns Refused (scheduler falls back to the normal prompt read) instead of Error.
## Doc impact
DS4.1 serve reads short single-card text prompts (chunk <= kShortChunk, read <= kShortPrompt, no pictures, nc_==1, no split/peer) beside running decode windows on a lowest-priority beside stream; long prompts keep between-chunk reads; multi-card, peer, images and split reads are Refused to the normal path. With serve --batch>=2, startup sets CUDA_MODULE_LOADING=EAGER because reads_beside() is now true by default (it was false).
## Before -> after
DS4.1 short prompts read between decode windows with the beside path off by default -> read beside decode windows by default (BASALT_DS41_BESIDE=0 to disable); beside_phase_ timeout returned Error and could leave a stale armed state -> returns Refused with CAS-cleared state and no stale 2.
## Limits
Measured at probe head 33645dec5 under the 90 GiB config; port re-anchored onto seat 01c4c4c5f; no build/bench run in this lane (bench pending). Re-anchored onto the stripped seat stack (wave ds41-beside-fix-seat); benchmark pending in this wave.
