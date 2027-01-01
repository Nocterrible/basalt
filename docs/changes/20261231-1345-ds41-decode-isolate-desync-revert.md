# ds41 batch decode post-attention graph REVERTED (seat stack, wave ds41-beside-fix-seat)
date: 2026-12-31
project: models-tranche
wave: ds41-beside-fix-seat
base_sha: 01c4c4c5f3c5ae03d549ba5903aa9ccafa06f350
ledger: 4547 4548 4479 4500 4503
files:
  - src/models/deepseek41/session_batch.cpp
  - src/models/deepseek41/session.cpp
  - src/models/deepseek41/session_internal.hpp
  - docs/changes/20261231-1345-ds41-decode-isolate-desync-revert.md
Doc: OPERATIONS / decode-batch-graphs
## What changed
- Reverts the desync change (289bbd99b + eb6286e2a, per-(layer,R) cached CUDA graph for the batch post-attention span) on a bench-only branch: Session::batch_layers_range launches hc_post / hc_mixes(stream_) / hc_pre_rms_norm / row fork+stage_rows / route_tokens / stage_ids / shared_expert_window raw again, on top of the headfast code (no mix_st_ branch).
- Removes the batch_post_g_ graph slot vector (member, init_card assign, free_card destroy loop) and the post_attn lambda + post_graph gate.
- Keeps the pre-existing headfast changes in the same span untouched.
## Doc impact
- Drops the desync change from the seat stack for good: the next seat build has no per-(layer,R) batch post-attention graph. The original feature note docs/changes/20261231-0130-ds41-batch-post-attn-graph.md stays as history.
## Before -> after
- batch decode post-attention span: one cached CUDA graph per (layer, rows) -> raw launches in the same order as the pre-desync code.
## Limits
- Lands on the seat stack (wave ds41-beside-fix-seat); build + QA + ABBA window follow in the wave. No behaviour change intended vs the pre-desync headfast code (the revert prep 1379f1149 was built and benched in wave ds41-decode-isolate).
