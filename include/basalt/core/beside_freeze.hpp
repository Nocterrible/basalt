// include/basalt/core/beside_freeze.hpp - DS4.1 beside short-read knobs and the dynamic expert-tier placement freeze.
#pragma once

#include <atomic>
#include <cstdlib>

namespace basalt::core {

/// BASALT_DS41_BESIDE=0 disables the DS4.1 beside short-read path (shipped default ON; measured PASS ledger 4462).
inline bool ds41_beside_enabled() {
    static const bool on = [] { const char* v = std::getenv("BASALT_DS41_BESIDE"); return !(v != nullptr && v[0] == '0'); }();
    return on;
}
/// BASALT_EXP_DS41_BESIDE_SHARE=0 forces the STQ CPU share OFF in short prompt chunks (bench arm only).
/// Default (unset / anything else): share ON (measured: share-off costs +202 ms ffn per ~840-token chunk and +19% read stretch).
inline bool ds41_beside_noshare() {
    static const bool off = [] { const char* v = std::getenv("BASALT_EXP_DS41_BESIDE_SHARE"); return v != nullptr && v[0] == '0'; }();
    return off;
}
/// BASALT_EXP_DS41_BESIDE_FREEZE=1: the B0_frozen arm (first short non-beside prompt chunk arms a persistent freeze).
inline bool ds41_beside_freeze_arm() {
    static const bool on = [] { const char* v = std::getenv("BASALT_EXP_DS41_BESIDE_FREEZE"); return v != nullptr && v[0] == '1'; }();
    return on;
}
/// Non-zero while expert-tier placement moves must not run (beside chunk in flight, or the B0_frozen latch).
inline std::atomic<int>& beside_freeze() { static std::atomic<int> f{0}; return f; }
inline bool beside_frozen() { return beside_freeze().load(std::memory_order_acquire) > 0; }

}  // namespace basalt::core
