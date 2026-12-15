
#include "vision_guard/pipeline/guard_engine.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2) return 0;
    vision_guard::pipeline::GuardEngine eng;
    std::span<const uint8_t> payload(data + 1, size - 1);
    switch (data[0] % 5) {
        case 0: (void)eng.process_shm_vision(payload); break;
        case 1: (void)eng.process_rtsp_onvif(payload, false); break;
        case 2: (void)eng.process_gige_gvcp(payload, false); break;
        case 3: (void)eng.process_dms_gaze(payload); break;
        default: (void)eng.process_v4l2_frame(payload); break;
    }
    eng.reset_airgap();
    return 0;
}
