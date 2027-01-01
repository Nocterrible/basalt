// tests/models/deepseek41/handoff_sync_test.cpp - D1 (ledger 4539): the capture-aware handoff sync helpers skip a
// stream that another thread is capturing, clear only the observed 900 on the caller's thread, leave no sticky
// per-thread CUDA error, and do not invalidate the capture.
#include "basalt/core/cuda_handoff_sync.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("handoff_sync_test: FAIL %s\n", what);
    ++fails;
}

}  // namespace

int main() {
    using basalt::core::sync_device_for_handoff;
    using basalt::core::sync_event_for_handoff;
    using basalt::core::sync_stream_for_handoff;

    cudaStream_t S = nullptr;
    cudaEvent_t ev = nullptr;
    uint32_t* src = nullptr;
    uint32_t* dst = nullptr;
    const cudaError_t init = cudaStreamCreate(&S);
    check(init == cudaSuccess, "create the stream");
    check(cudaMalloc(&src, sizeof(uint32_t)) == cudaSuccess, "allocate src");
    check(cudaMalloc(&dst, sizeof(uint32_t)) == cudaSuccess, "allocate dst");
    uint32_t h_src = 0x12345678u, h_dst = 0u;
    check(cudaMemcpy(src, &h_src, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, "seed src");
    check(cudaMemcpy(dst, &h_dst, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, "zero dst");

    // 1. Non-capturing path: the helper syncs the stream and the copy lands.
    std::string err;
    check(cudaMemcpyAsync(dst, src, sizeof(uint32_t), cudaMemcpyDeviceToDevice, S) == cudaSuccess,
          "enqueue the plain copy");
    err.clear();
    check(sync_stream_for_handoff(S, "test", "plain", err) && err.empty(), "plain stream syncs, no error");
    h_dst = 0u;
    check(cudaMemcpy(&h_dst, dst, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "read dst back");
    check(h_dst == h_src, "the plain copy landed");

    // 2. Capture by ANOTHER thread: helper from this thread returns true, leaves no sticky 900, the capture survives.
    {
        std::atomic<bool> capturing{false}, done{false};
        std::atomic<int> end_code{static_cast<int>(cudaErrorInvalidValue)};
        std::thread t([&] {
            (void) cudaStreamBeginCapture(S, cudaStreamCaptureModeRelaxed);
            (void) cudaMemcpyAsync(dst, src, sizeof(uint32_t), cudaMemcpyDeviceToDevice, S);
            capturing = true;
            while (!done) std::this_thread::yield();
            cudaGraph_t g = nullptr;
            const cudaError_t ec = cudaStreamEndCapture(S, &g);
            if (g) (void) cudaGraphDestroy(g);
            end_code = static_cast<int>(ec);
        });
        while (!capturing) std::this_thread::yield();
        err.clear();
        check(sync_stream_for_handoff(S, "test", "capture", err) && err.empty(),
              "handoff sync on a capturing stream returns true with no error");
        check(cudaGetLastError() == cudaSuccess, "no sticky 900 on the caller after the helper");
        const cudaError_t raw = cudaStreamSynchronize(S);
        check(raw == cudaErrorStreamCaptureUnsupported, "raw stream sync really returns 900 during the capture");
        (void) cudaGetLastError();   // clear only the 900 the probe above caused
        done = true;
        t.join();
        check(end_code.load() == static_cast<int>(cudaSuccess), "the capture ends cleanly (not invalidated)");
        check(cudaStreamSynchronize(S) == cudaSuccess, "the stream syncs normally once the capture ended");
    }

    // 3. Event recorded on a non-capturing stream syncs through the event helper.
    {
        cudaMemcpyAsync(dst, src, sizeof(uint32_t), cudaMemcpyDeviceToDevice, S);
        check(cudaEventCreate(&ev) == cudaSuccess, "create the event");
        check(cudaEventRecord(ev, S) == cudaSuccess, "record the event");
        err.clear();
        check(sync_event_for_handoff(ev, "test", "event", err) && err.empty(), "event syncs, no error");
        check(cudaEventDestroy(ev) == cudaSuccess, "destroy the event");
        ev = nullptr;
    }

    // 4. Device-wide sync from this thread while the other thread holds a capture on S: accepted either way (900
    // skipped or a normal sync), no sticky error on this thread, capture still ends.
    {
        std::atomic<bool> capturing{false}, done{false};
        std::atomic<int> end_code{static_cast<int>(cudaErrorInvalidValue)};
        std::thread t([&] {
            (void) cudaStreamBeginCapture(S, cudaStreamCaptureModeRelaxed);
            (void) cudaMemcpyAsync(dst, src, sizeof(uint32_t), cudaMemcpyDeviceToDevice, S);
            capturing = true;
            while (!done) std::this_thread::yield();
            cudaGraph_t g = nullptr;
            const cudaError_t ec = cudaStreamEndCapture(S, &g);
            if (g) (void) cudaGraphDestroy(g);
            end_code = static_cast<int>(ec);
        });
        while (!capturing) std::this_thread::yield();
        err.clear();
        check(sync_device_for_handoff("test", "device", err) && err.empty(),
              "device sync during a capture returns true with no error");
        check(cudaGetLastError() == cudaSuccess, "no sticky 900 on the caller after the device helper");
        done = true;
        t.join();
        check(end_code.load() == static_cast<int>(cudaSuccess), "the capture ends cleanly after a device sync");
    }

    if (src) (void) cudaFree(src);
    if (dst) (void) cudaFree(dst);
    if (S) (void) cudaStreamDestroy(S);
    (void) cudaGetLastError();

    if (fails == 0) std::printf("handoff_sync_test: PASS\n");
    return fails ? 1 : 0;
}
