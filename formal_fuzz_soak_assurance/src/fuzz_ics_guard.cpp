
#include "ics_guard/pipeline/guard_engine.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) return 0;
    ics_guard::pipeline::GuardEngine eng;
    std::span<const uint8_t> payload(data + 1, size - 1);
    switch (data[0] % 3) {
        case 0: (void)eng.process_modbus(payload); break;
        case 1: (void)eng.process_s7comm(payload); break;
        default: (void)eng.process_iec104(payload); break;
    }
    eng.reset_airgap();
    return 0;
}
