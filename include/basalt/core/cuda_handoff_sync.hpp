// include/basalt/core/cuda_handoff_sync.hpp - sync a stream/event/device from a thread that may be a bystander to
// another thread's CUDA graph capture (D1, ledger 4539).
//
// cudaStreamSynchronize / cudaEventSynchronize / cudaDeviceSynchronize return cudaErrorStreamCaptureUnsupported (900)
// when a stream is capturing. Ignoring the return leaves a sticky per-thread CUDA error that the next ck()-style
// cudaGetLastError() poll misattributes to an unrelated kernel and exits the engine. These helpers skip and log on
// capture (the capturing thread's work is not the caller's to wait on), clear ONLY the observed 900 with
// cudaGetLastError(), and report any other CUDA error through `err`.
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <string>

namespace basalt::core {

/// Sync `stream` from a thread that may not own it. True when synced or when capture was detected (skip is safe);
/// false with `err` set on any other CUDA error.
inline bool sync_stream_for_handoff(cudaStream_t stream, const char* tag, const char* what, std::string& err) {
    if (!stream) return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t q = cudaStreamIsCapturing(stream, &cap);
    if (q == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        basalt::log::warn(tag, "handoff sync skipped on a capturing stream (%s)", what);
        return true;
    }
    if (q != cudaSuccess) (void) cudaGetLastError();   // a failed probe leaves its own error; clear it, still sync
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorStreamCaptureUnsupported) {   // capture began between the probe and the sync: skip + clear ONLY this 900
        (void) cudaGetLastError();
        basalt::log::warn(tag, "handoff sync skipped on a capturing stream (%s)", what);
        return true;
    }
    err = cuda_error_message(tag, what, e);
    return false;
}

/// Wait `ev` from a thread that may not own the recording stream: 900 (capture) is skipped + cleared + logged.
inline bool sync_event_for_handoff(cudaEvent_t ev, const char* tag, const char* what, std::string& err) {
    if (!ev) return true;
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        basalt::log::warn(tag, "handoff sync skipped on a capturing stream (%s)", what);
        return true;
    }
    err = cuda_error_message(tag, what, e);
    return false;
}

/// cudaDeviceSynchronize from a thread that may not own the capturing stream: 900 is skipped + cleared + logged.
inline bool sync_device_for_handoff(const char* tag, const char* what, std::string& err) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return true;
    if (e == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        basalt::log::warn(tag, "handoff sync skipped on a capturing stream (%s)", what);
        return true;
    }
    err = cuda_error_message(tag, what, e);
    return false;
}

}  // namespace basalt::core
