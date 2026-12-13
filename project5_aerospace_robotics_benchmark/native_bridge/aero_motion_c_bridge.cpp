// Additive C-ABI bridge linking /home/kami/ccsds-guard/build/libccsds_guard.so
// and /home/kami/motion-guard/build/libmotion_guard.so without touching base repos.
#include "ccsds_guard/ccsds_guard.hpp"
#include "ccsds_guard/defense/rover_slip_cbf.hpp"
#include "motion_guard/motion_guard.hpp"
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" {

// -------------------- CCSDS-GUARD BRIDGE --------------------
void* bridge_ccsds_create() noexcept {
    return new ccsds_guard::pipeline::GuardEngine();
}

void bridge_ccsds_destroy(void* handle) noexcept {
    delete static_cast<ccsds_guard::pipeline::GuardEngine*>(handle);
}

void bridge_ccsds_reset(void* handle) noexcept {
    static_cast<ccsds_guard::pipeline::GuardEngine*>(handle)->reset_tripwire();
}

uint8_t bridge_ccsds_process_frame(void* handle, const uint8_t* data, size_t len) noexcept {
    auto* eng = static_cast<ccsds_guard::pipeline::GuardEngine*>(handle);
    return static_cast<uint8_t>(eng->process_ccsds_frame(std::span<const uint8_t>(data, len)));
}

uint16_t bridge_ccsds_crc16(const uint8_t* data, size_t len) noexcept {
    return ccsds_guard::ccsds::TcFrameParser::compute_crc16_ccitt(std::span<const uint8_t>(data, len));
}

uint8_t bridge_stanag_process(
    void* handle, const uint8_t* data, size_t len,
    double wx, double wy, double wz, double t_sec, int64_t sys_us
) noexcept {
    auto* eng = static_cast<ccsds_guard::pipeline::GuardEngine*>(handle);
    ccsds_guard::Vector3D wp{wx, wy, wz};
    return static_cast<uint8_t>(eng->process_stanag_command(std::span<const uint8_t>(data, len), wp, t_sec, sys_us));
}

uint8_t bridge_rover_slip_eval(
    double vx_mps, double wheel_v_mps, double pitch_deg, double roll_deg,
    double pitch_rate_dps, double roll_rate_dps, double gravity_mps2
) noexcept {
    ccsds_guard::defense::RoverTerrainState st{vx_mps, wheel_v_mps, pitch_deg, roll_deg, pitch_rate_dps, roll_rate_dps};
    ccsds_guard::defense::SoilBurckhardtParams soil{};
    soil.gravity_mps2 = gravity_mps2;
    return static_cast<uint8_t>(ccsds_guard::defense::RoverSlipDetector::evaluate(st, {}, soil));
}

void bridge_rover_slip_step_rk4(
    double* vx_mps, double* wheel_v_mps, double* pitch_deg, double* roll_deg,
    double* pitch_rate_dps, double* roll_rate_dps, double dt_sec, double gravity_mps2
) noexcept {
    ccsds_guard::defense::RoverTerrainState st{*vx_mps, *wheel_v_mps, *pitch_deg, *roll_deg, *pitch_rate_dps, *roll_rate_dps};
    ccsds_guard::defense::SoilBurckhardtParams soil{};
    soil.gravity_mps2 = gravity_mps2;
    ccsds_guard::defense::RoverSlipDetector::step_rk4(st, dt_sec, soil);
    *vx_mps = st.vx_mps;
    *wheel_v_mps = st.wheel_v_mps;
    *pitch_deg = st.pitch_deg;
    *roll_deg = st.roll_deg;
    *pitch_rate_dps = st.pitch_rate_dps;
    *roll_rate_dps = st.roll_rate_dps;
}

bool bridge_gps_validate(void* gps_handle, double x, double y, double z, double t_sec) noexcept {
    auto* det = static_cast<ccsds_guard::defense::GpsSpoofDetector*>(gps_handle);
    return det->validate_kinematics(ccsds_guard::Vector3D{x, y, z}, t_sec);
}

void* bridge_gps_create(double max_vel, double max_acc) noexcept {
    return new ccsds_guard::defense::GpsSpoofDetector({max_vel, max_acc});
}

void bridge_gps_destroy(void* gps_handle) noexcept {
    delete static_cast<ccsds_guard::defense::GpsSpoofDetector*>(gps_handle);
}

// -------------------- MOTION-GUARD BRIDGE --------------------
void* bridge_motion_create() noexcept {
    return new motion_guard::pipeline::GuardEngine();
}

void bridge_motion_destroy(void* handle) noexcept {
    delete static_cast<motion_guard::pipeline::GuardEngine*>(handle);
}

void bridge_motion_reset(void* handle) noexcept {
    static_cast<motion_guard::pipeline::GuardEngine*>(handle)->reset_airgap();
}

uint8_t bridge_motion_ethercat(void* handle, const uint8_t* data, size_t len) noexcept {
    auto* eng = static_cast<motion_guard::pipeline::GuardEngine*>(handle);
    return static_cast<uint8_t>(eng->process_ethercat_l2(std::span<const uint8_t>(data, len)));
}

uint8_t bridge_motion_canfd(void* handle, const uint8_t* data, size_t len) noexcept {
    auto* eng = static_cast<motion_guard::pipeline::GuardEngine*>(handle);
    return static_cast<uint8_t>(eng->process_canfd(std::span<const uint8_t>(data, len)));
}

uint8_t bridge_motion_surgical_tsn(void* handle, const uint8_t* data, size_t len, uint64_t rx_ptp_ns) noexcept {
    auto* eng = static_cast<motion_guard::pipeline::GuardEngine*>(handle);
    return static_cast<uint8_t>(eng->process_surgical_tsn(std::span<const uint8_t>(data, len), rx_ptp_ns));
}

uint8_t bridge_motion_cbf(double pos_mm, double vel_mps, double accel_mps2, double torque_nm) noexcept {
    motion_guard::MotionState st{pos_mm, vel_mps, accel_mps2, torque_nm};
    return static_cast<uint8_t>(motion_guard::defense::MotionCbfGate::evaluate(st));
}

// -------------------- TIGHT C++20 NANOSECOND BENCHMARK KERNELS --------------------
double bridge_bench_motion_cbf_ns(int n_iters) noexcept {
    volatile uint8_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) {
        motion_guard::MotionState st{120.0, 1.0 + 0.0001 * (i & 63), 0.5, 40.0};
        sink = static_cast<uint8_t>(motion_guard::defense::MotionCbfGate::evaluate(st));
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n_iters);
}

double bridge_bench_rover_slip_ns(int n_iters) noexcept {
    volatile uint8_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) {
        ccsds_guard::defense::RoverTerrainState st{0.25, 0.30, 5.0 + 0.01 * (i & 31), 2.0, 0.0, 0.0};
        sink = static_cast<uint8_t>(ccsds_guard::defense::RoverSlipDetector::evaluate(st));
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n_iters);
}

} // extern "C"