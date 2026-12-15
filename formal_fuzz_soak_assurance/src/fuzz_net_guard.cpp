
#include "net_guard/pipeline/guard_engine.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) return 0;
    net_guard::pipeline::GuardEngine eng;
    std::span<const uint8_t> payload(data + 1, size - 1);
    switch (data[0] % 5) {
        case 0: (void)eng.process_gtpu(payload); break;
        case 1: (void)eng.process_goose_l2(payload); break;
        case 2: (void)eng.process_itch_order(payload); break;
        case 3: (void)eng.process_oran_e2(payload, false); break;
        default: (void)eng.process_pqc_tls(payload, true); break;
    }
    eng.reset_airgap();
    return 0;
}
