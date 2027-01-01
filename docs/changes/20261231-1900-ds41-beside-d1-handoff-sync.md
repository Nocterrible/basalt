# ds41 D1 crash patch: capture-aware handoff sync + ck() launch-error attribution fix
date: 2026-12-31
project: models-tranche
wave: ds41-beside-fix-seat
base_sha: 01c4c4c5f3c5ae03d549ba5903aa9ccafa06f350
ledger: 4539 4547 4548
files:
  - include/basalt/core/cuda_handoff_sync.hpp
  - src/models/deepseek41/session_prompt.cpp
  - src/models/deepseek41/prefill.cpp
  - src/models/deepseek41/attn_batch.cpp
  - src/models/deepseek41/ops_kernels.cpp
  - src/prefill/moe_mxfp8.cu
  - src/prefill/moe_mmq.cu
  - tests/models/deepseek41/handoff_sync_test.cpp
  - cmake/tests_host.cmake
  - docs/changes/20261231-1900-ds41-beside-d1-handoff-sync.md
Doc: OPERATIONS / beside-prefill
## What changed
- Part 1: new header include/basalt/core/cuda_handoff_sync.hpp with sync_stream_for_handoff / sync_event_for_handoff / sync_device_for_handoff: cudaStreamIsCapturing first; on capture (cudaErrorStreamCaptureUnsupported, 900) skip + log + clear ONLY the observed error with cudaGetLastError(); other errors propagated through `err`. Session::detach_short_prompt (session_prompt.cpp) and PrefillImpl::sync_streams (prefill.cpp) now use sync_stream_for_handoff. Unit test tests/models/deepseek41/handoff_sync_test.cpp registered as basalt_gpu_test handoff_sync_test in cmake/tests_host.cmake.
- Part 2: attn_batch.cpp Impl::detach and Impl::~Impl use sync_event_for_handoff; upload_positions uses cudaStreamWaitEvent on the chunk stream (900 cleared + logged); ops_kernels.cpp stage_token and ensure_positions cudaDeviceSynchronize sites use sync_device_for_handoff with err propagation.
- Part 3: ck() misattribution fix: ck_clear_stale() (cudaPeekAtLastError before the launch, cudaGetLastError after, logged by error code) added in src/prefill/moe_mxfp8.cu (before every launch whose post-check is ck(): plan_blocks_for, launch_quantize, swiglu_clamped_quantize, write_table, run) and in src/prefill/moe_mmq.cu quantize(); the ck() error path itself (log + std::exit(1)) is unchanged.
## Doc impact
OPERATIONS/beside-prefill: the beside worker thread's syncs on a previous shared-prefill holder's stream (detach_short_prompt, sync_streams, attn_batch detach/upload_positions, ops_kernels device syncs) no longer leave a sticky per-thread CUDA 900 while the holder's decode stream is inside a CUDA graph capture; ck() no longer blames an unrelated kernel launch for a stale error. The D1 chain: beside worker calls holder->detach_short_prompt()/prefill_->detach() -> cudaStreamSynchronize on the previous holder's stream during a graph capture returns 900 (return ignored) -> sticky per-thread last error -> next ck() poll kills the engine as "prefill mxfp8: quantize_rows: operation not permitted when stream is capturing".
## Before -> after
Raw cudaStreamSynchronize / cudaEventSynchronize / cudaDeviceSynchronize ignored returns during capture and left a sticky 900 that ck() misattributed -> capture-aware helpers skip + clear + log 900, propagate other errors, and ck_clear_stale() drops any earlier stale error before a launch.
## Limits
CUDA 13.4 (driver 13050), measured: a bystander's cudaDeviceSynchronize returning 900 during another thread's Relaxed capture invalidates that capture (cudaStreamEndCapture -> 901 cudaErrorStreamCaptureInvalidated); the pre-patch code called the same unchecked cudaDeviceSynchronize at the ops_kernels sites, so this is not a regression - the patch fixes the sticky-900 misattribution. run_graph (session_internal.hpp) treats a non-success cudaStreamEndCapture as a hard failure, so the confirm window is the positive control (zero 'graph capture:' / capture errors expected). The stream/event helpers are query-only on the capturing stream and do not invalidate (probe A). handoff_sync_test (gpu) + 14 affected ctests are QA stage 2; ABBA window pending in the wave.
