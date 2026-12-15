
#include "ccsds_guard/pipeline/guard_engine.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) return 0;
    ccsds_guard::pipeline::GuardEngine eng;
    std::span<const uint8_t> payload(data + 1, size - 1);
    if ((data[0] & 1) == 0) {
        (void)eng.process_ccsds_frame(payload);
    } else {
        ccsds_guard::Vector3D wp{};
        (void)eng.process_stanag_command(payload, wp, 1.0, 1000000LL);
    }
    eng.reset_tripwire();
    return 0;
}
