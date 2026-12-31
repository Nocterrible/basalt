# ds41 batch decode post-attention graph (per layer, rows)
date: 2026-12-31
project: models-tranche
wave: ds41-decode-desync
base_sha: c3500f696084c8be19189a17c2cd0c7ef59e65a9
ledger: 4341
files:
  - src/models/deepseek41/session_batch.cpp
  - src/models/deepseek41/session.cpp
  - src/models/deepseek41/session_internal.hpp
  - docs/changes/20261231-0130-ds41-batch-post-attn-graph.md
Doc: OPERATIONS / decode-batch-graphs
## What changed
- The N=8 batch decode path (`Session::batch_layers_range`) replays the post-attention through shared-expert span (hc_post, the mix_st_ fork/hc_mixes/join, ffn norm, the row_st_ fork/stage_rows/join, route_tokens, stage_ids, shared_expert_window) as one cached CUDA graph per (layer, rows), on the existing `Session::run_graph` mechanism.
- Gate: `!split_ && !lossy_ && m_.adapters() == nullptr && dump_dir_.empty() && card == 0 && graph_capable()`; the non-gated path launches the same calls raw in the same order as before.
- Graph slots (`batch_post_g_`, indexed `layer * (batch_rows() + 1) + R`) are allocated per card in `init_card` and destroyed with the card in `free_card`.
## Doc impact
- OPERATIONS/decode: the single-card batch decode path launches one graph per layer for the post-attention span instead of ~10 raw kernel launches; graphs are cached per (layer, rows) and freed with the card.
## Before -> after
- batch decode layer launched ~10 raw kernels for the post-attention span -> one cached graph launch per (layer, rows).
## Limits
- Untested at runtime (compiled and benched in the following :18033 window); single-card only; adapter, lossy-routing, split-card and dump paths do not use the graph.
