// Additive C-ABI shim linking compiled /home/kami/vision-guard/build/libvision_guard.so
// and /home/kami/motion-guard/build/libmotion_guard.so with zero modifications to base repos.
#include "vision_guard/vision_guard.hpp"
#include "motion_guard/motion_guard.hpp"
#include <cstdint>
#include <cstring>
#include <span>

static vision_guard::protocols::ShmVisionValidator g_vis_validator;

extern "C" {

uint8_t bridge_vision_validate(
    uint32_t cam_id,
    uint32_t frame_seq,
    uint8_t  ram_only_ephemeral,
    float    entropy_score,
    float    saturation_pct,
    float    anomaly_score,
    bool     reset_validator
) noexcept {
    if (reset_validator) {
        g_vis_validator.reset();
    }
    vision_guard::protocols::ShmVisionHeader hdr{};
    hdr.magic = vision_guard::protocols::ShmVisionValidator::MAGIC_VIS1;
    hdr.camera_id = cam_id;
    hdr.frame_seq = frame_seq;
    hdr.width = 64;
    hdr.height = 1;
    hdr.pixel_format = 2;
    hdr.ram_only_ephemeral = ram_only_ephemeral;
    hdr.entropy_score = entropy_score;
    hdr.saturation_pct = saturation_pct;
    hdr.anomaly_score = anomaly_score;

    uint8_t buf[sizeof(hdr)];
    std::memcpy(buf, &hdr, sizeof(hdr));
    return static_cast<uint8_t>(
        g_vis_validator.validate_frame(std::span<const uint8_t>(buf, sizeof(buf)))
    );
}

uint8_t bridge_motion_slot_validate(
    uint32_t node_id,
    float    velocity_mps,
    float    accel_mps2,
    float    min_obstacle_m,
    float    brake_temp_c
) noexcept {
    motion_guard::protocols::ShmMotionFrame fr{};
    fr.magic = motion_guard::protocols::ShmMotionValidator::MAGIC_MOT1;
    fr.node_id = node_id;
    fr.velocity_mps = velocity_mps;
    fr.accel_mps2 = accel_mps2;
    fr.min_obstacle_m = min_obstacle_m;
    fr.brake_temp_c = brake_temp_c;

    uint8_t buf[sizeof(fr)];
    std::memcpy(buf, &fr, sizeof(fr));
    return static_cast<uint8_t>(
        motion_guard::protocols::ShmMotionValidator::validate_slot(std::span<const uint8_t>(buf, sizeof(buf)))
    );
}

uint8_t bridge_motion_cbf_eval(
    double pos_mm,
    double vel_mps,
    double acc_mps2,
    double torque_nm,
    double max_vel_mps,
    double nagumo_alpha
) noexcept {
    motion_guard::MotionState st{pos_mm, vel_mps, acc_mps2, torque_nm};
    motion_guard::defense::MotionCbfLimits lim{};
    lim.max_velocity_mps = max_vel_mps;
    lim.nagumo_alpha = nagumo_alpha;
    return static_cast<uint8_t>(
        motion_guard::defense::MotionCbfGate::evaluate(st, lim)
    );
}

} // extern "C"