# ds41 decode headfast: sparse_mqa tile 32 + hc_mixes serialized into the main stream

date: 2026-12-31
project: models-tranche
wave: ds41-decode-headfast
base_sha: 62b401a698cad13926da18d614aa24db0d895c0d
ledger: 4400
files:
  - src/models/deepseek41/ops_kernels_internal.hpp
  - src/models/deepseek41/ops_kernels.cpp
  - src/models/deepseek41/ops_kernels_attn.cpp
  - src/models/deepseek41/session_batch.cpp
  - src/models/deepseek41/session_step.cpp
  - src/models/deepseek41/session.cpp
  - src/models/deepseek41/session_internal.hpp
Doc: FEATURES / ds41 decode batch head

## What changed

- A1: `KernelOps::kMqaBatchTile = 32` (ops_kernels_internal.hpp); the card `mws`
  workspace is sized `sparse_mqa_workspace_floats(kMqaBatchTile, kTopK) + 64`
  (ops_kernels.cpp); the batch path calls
  `sparse_mqa_batch(ba, kMqaBatchTile, mws_, stream)` (ops_kernels_attn.cpp), so
  an R~21-30 row batch window runs 1-2 tiles instead of 3-4. The single-segment
  `sparse_mqa` call and dspark's own mws are untouched.
- A2: `hc_mixes(attn)` and `hc_mixes(ffn)` now run in stream order on the main
  stream; the `mix_st_` stream and `mix_ev_[0..3]` fork/join are deleted across
  session_batch.cpp, session_step.cpp, session.cpp, and session_internal.hpp.
  The `row_st_`/`eng_st_` forks and `adapt_window` are untouched, and the
  single-stream ordering holds in `run_head`/`run_tail` graph capture.

## Doc impact

FEATURES / ds41 decode batch head: batch decode uses a 32-row sparse_mqa tile
and a single-stream hc_mixes order; no behaviour change beyond launch counts
and stream topology.

## Before -> after

Batch sparse_mqa tiles at 8 rows with hc_mixes on a side stream -> batch
sparse_mqa tiles at 32 rows with hc_mixes serialized on the main stream.

## Limits

Deployment config: 90 GiB EXL3 pack, `--kv fp8`. The ws_cap=32 parity leg in
`attn_mqa_parity.cpp` covers only the Fp8/Fp4 tensor-core batch kernels:
`mqa_partial_batch_kernel<RowF16,RowF16>` (`--kv fp16`) is tiled at 32 too but
is not run at ws_cap 32 (correct by inspection: blockIdx.z, no tile-cap array).
No timing measurement is in this note.
