
#include "ics_guard/defense/cbf_safety_gate.hpp"
#include "motion_guard/defense/motion_cbf_gate.hpp"
#include "ccsds_guard/defense/rover_slip_cbf.hpp"
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    int passed = 0, total = 0;
    auto check = [&](const char* name, bool cond) {
        ++total;
        if (cond) ++passed;
        else std::cerr << "FAIL: " << name << "\n";
    };

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const double dmax = std::numeric_limits<double>::max();

    // 1. motion-guard MotionCbfGate::evaluate
    motion_guard::defense::MotionCbfLimits mlim{};
    mlim.max_position_mm = 500.0;
    mlim.max_velocity_mps = 1.5;
    mlim.max_torque_nm = 80.0;
    mlim.nagumo_alpha = 2.0;

    motion_guard::MotionState ms_safe{};
    ms_safe.position_mm = 100.0; ms_safe.velocity_mps = 0.5; ms_safe.accel_mps2 = 0.0; ms_safe.torque_nm = 20.0;
    check("motion_safe_pass", motion_guard::defense::MotionCbfGate::evaluate(ms_safe, mlim) == motion_guard::GuardStatus::PASS);

    for (double bad : {qnan, pinf, ninf}) {
        motion_guard::MotionState ms = ms_safe; ms.velocity_mps = bad;
        check("motion_nonfinite_v", motion_guard::defense::MotionCbfGate::evaluate(ms, mlim) != motion_guard::GuardStatus::PASS);
        ms = ms_safe; ms.accel_mps2 = bad;
        check("motion_nonfinite_a", motion_guard::defense::MotionCbfGate::evaluate(ms, mlim) != motion_guard::GuardStatus::PASS);
    }
    motion_guard::MotionState ms_eps = ms_safe;
    ms_eps.velocity_mps = 1.5; ms_eps.accel_mps2 = 1e-12;
    check("motion_boundary_violation_1e-12", motion_guard::defense::MotionCbfGate::evaluate(ms_eps, mlim) != motion_guard::GuardStatus::PASS);

    motion_guard::MotionState ms_max = ms_safe; ms_max.torque_nm = dmax;
    check("motion_dbl_max_torque", motion_guard::defense::MotionCbfGate::evaluate(ms_max, mlim) != motion_guard::GuardStatus::PASS);

    // 2. ccsds-guard RoverSlipDetector::evaluate
    ccsds_guard::defense::RoverSafetyLimits rlim{};
    rlim.critical_tip_deg = 32.0; rlim.nagumo_alpha = 0.5; rlim.max_slip_ratio = 0.4; rlim.min_traction_mu = 0.15;
    ccsds_guard::defense::SoilBurckhardtParams soil{};
    soil.c1 = 0.86; soil.c2 = 33.82; soil.c3 = 0.35; soil.gravity_mps2 = 3.721;

    ccsds_guard::defense::RoverTerrainState rs_safe{};
    rs_safe.vx_mps = 0.5; rs_safe.wheel_v_mps = 0.55; rs_safe.pitch_deg = 8.0; rs_safe.roll_deg = 2.0;
    rs_safe.pitch_rate_dps = 0.0; rs_safe.roll_rate_dps = 0.0;
    check("rover_safe_pass", ccsds_guard::defense::RoverSlipDetector::evaluate(rs_safe, rlim, soil) == ccsds_guard::defense::RoverSlipStatus::PASS);

    for (double bad : {qnan, pinf, ninf}) {
        auto rs = rs_safe; rs.pitch_deg = bad;
        check("rover_nonfinite_pitch", ccsds_guard::defense::RoverSlipDetector::evaluate(rs, rlim, soil) == ccsds_guard::defense::RoverSlipStatus::REJECT_INVALID_TELEMETRY);
    }
    auto rs_tip = rs_safe; rs_tip.pitch_deg = 32.0; rs_tip.roll_deg = 0.0; rs_tip.pitch_rate_dps = 1e-9;
    check("rover_tip_boundary_violation", ccsds_guard::defense::RoverSlipDetector::evaluate(rs_tip, rlim, soil) == ccsds_guard::defense::RoverSlipStatus::REJECT_CRITICAL_TIP_ANGLE);

    // 3. ics-guard CbfSafetyGate::evaluate
    ics_guard::defense::CbfSafetyLimits ilim{};
    ilim.max_temp_c = 120.0; ilim.max_vibration = 2800.0; ilim.max_pressure_psi = 150.0; ilim.nagumo_alpha = 0.5;
    plant_state_t ps_safe{}; ps_safe.temperature = 65.0; ps_safe.vibration = 800.0; ps_safe.pressure = 80.0;
    plant_control_t pc_safe{}; pc_safe.heater_power = 0.1; pc_safe.pump_speed = 0.2; pc_safe.valve_opening = 0.5;
    check("ics_safe_pass", ics_guard::defense::CbfSafetyGate::evaluate(ps_safe, pc_safe, ilim) == ics_guard::GuardStatus::PASS);

    plant_state_t ps_hot = ps_safe; ps_hot.temperature = 120.01;
    check("ics_overtemp_reject", ics_guard::defense::CbfSafetyGate::evaluate(ps_hot, pc_safe, ilim) == ics_guard::GuardStatus::REJECT_CBF_INVARIANCE_BREACH);

    plant_state_t ps_edge = ps_safe; ps_edge.temperature = 119.99;
    plant_control_t pc_max{}; pc_max.heater_power = 1.0; pc_max.pump_speed = 0.5; pc_max.valve_opening = 0.0;
    check("ics_nagumo_dot_reject", ics_guard::defense::CbfSafetyGate::evaluate(ps_edge, pc_max, ilim) == ics_guard::GuardStatus::REJECT_CBF_INVARIANCE_BREACH);

    std::cout << passed << "/" << total << "\n";
    return (passed == total) ? 0 : 1;
}
