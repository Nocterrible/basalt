# ds41 decode batch: ragged multi-segment indexer_batch (row-tiled indexer)
date: 2026-12-31
project: models-tranche
wave: ds41-decode-headfast
base_sha: 62b401a698cad13926da18d614aa24db0d895c0d
ledger: 4400
files:
  - include/basalt/models/deepseek41/attn_index.hpp
  - src/models/deepseek41/kernels/attn_index.cu
  - src/models/deepseek41/ops_kernels_attn.cpp
  - src/models/deepseek41/kernels/attn_index_parity.cpp
Doc: FEATURES / ds41 decode batch head
## What changed
- New indexer entry point `indexer_batch` (attn_index.hpp, attn_index.cu) runs a ragged multi-segment indexer over n_rows rows in tiles of up to kMaxT (8) rows across segment boundaries, reusing the existing per-8-row indexer workspace and the existing score/block-max/select kernels via pointer shifts; bitwise identical to indexer_select() called once per segment. CacheFormat::Fp8 only (throws invalid otherwise); validates n_rows in 1..kMaxRows, row_seg < kMaxRows, non-null seg_ik entries and workspace.
- KernelOps::attn_rows (ops_kernels_attn.cpp) takes the new path only for a multi-segment Fp8 batch window: the first segment's indexer weights no longer run beside the query path (index_seg(0) is skipped), and the per-segment indexer_weights/indexer_rank loop is replaced by ONE indexer_batch call after the query latent event (br_ev_[2]): ceil(R/8) tiles (3-4 for the R~21-30 window) instead of n_segs serial chains; w_q read once per tile instead of once per segment.
- Single-segment and Fp16 paths are byte-identical to before; the compressor loop is unchanged.
- attn_index_parity.cpp adds `test_indexer_batch`: 3 segments (rows {3,6,2}, R=11, one segment crossing the 8-row tile boundary), different index keys and positions per segment, Full/Level1/Level2 compared bitwise (out_ids, out_n; Level1 also cand_ids, cand_n) against per-segment indexer_select, plus a non-vacuous check that segments differ.
## Doc impact
FEATURES / ds41 decode batch head: the decode batch attention indexer is now tiled across segments (one indexer_weights+rank sequence per <=8-row tile in Fp8 multi-segment windows) instead of once per segment; indexer_batch is the ragged multi-segment indexer entry point (Fp8 only; Fp16 multi-segment windows and single-segment windows keep the per-segment indexer_select path).
## Before -> after
multi-segment Fp8 decode window ran indexer_weights+indexer_rank once per segment (n_segs serial chains, w_q read n_segs times) -> one indexer_batch over the window's rows in tiles of <=8 rows, w_q read once per tile, bitwise identical outputs
## Limits
- indexer_batch handles CacheFormat::Fp8 only by design; Fp16 multi-segment windows stay on the per-segment loop.
- Bitwise parity covered on GPU by ds41_attn_index_parity (test_indexer_batch) for Full/Level1/Level2 at ratio 1; ratio 2 and in-engine batch windows are not separately exercised by this test.
- No timing measurement in this note.
- Per same-segment runs of 1-4 rows the score uses launch_idx_score_tc<kTcTok=8> (512 threads) where indexer_rank picked the <2>/<4>/single-token templates; bitwise equal by the pre-existing T-invariance test, perf-only.
