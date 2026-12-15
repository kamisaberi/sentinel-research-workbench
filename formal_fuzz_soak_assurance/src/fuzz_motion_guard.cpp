
#include "motion_guard/pipeline/guard_engine.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) return 0;
    motion_guard::pipeline::GuardEngine eng;
    std::span<const uint8_t> payload(data + 1, size - 1);
    switch (data[0] % 4) {
        case 0: (void)eng.process_ethercat_l2(payload); break;
        case 1: (void)eng.process_canfd(payload); break;
        case 2: (void)eng.process_shm_motion(payload); break;
        default: (void)eng.process_surgical_tsn(payload, 1000000ULL + size); break;
    }
    eng.reset_airgap();
    return 0;
}
