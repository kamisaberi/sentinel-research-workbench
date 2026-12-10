// Additive C-ABI bridge linking cleanly to /home/kami/ics-guard/build/libics_guard.so
// Zero modifications to /home/kami/ics-guard/.
#include "ics_guard/ics_guard.hpp"
#include <cstdint>
#include <cstddef>
#include <span>

extern "C" {

uint8_t bridge_validate_modbus(
    const uint8_t* data, size_t len, bool allow_writes, uint16_t prot_start, uint16_t prot_end
) noexcept {
    ics_guard::protocols::ModbusPolicy pol{allow_writes, prot_start, prot_end};
    return static_cast<uint8_t>(
        ics_guard::protocols::ModbusTcpValidator::validate(std::span<const uint8_t>(data, len), pol)
    );
}

uint8_t bridge_validate_s7comm(
    const uint8_t* data, size_t len, bool allow_db_writes, bool block_plc_control
) noexcept {
    ics_guard::protocols::S7Policy pol{allow_db_writes, block_plc_control};
    return static_cast<uint8_t>(
        ics_guard::protocols::S7CommValidator::validate(std::span<const uint8_t>(data, len), pol)
    );
}

uint8_t bridge_validate_iec104(
    const uint8_t* data, size_t len, bool allow_activation
) noexcept {
    ics_guard::protocols::Iec104Policy pol{allow_activation};
    return static_cast<uint8_t>(
        ics_guard::protocols::Iec104Validator::validate(std::span<const uint8_t>(data, len), pol)
    );
}

uint8_t bridge_validate_synchrophasor(
    double freq_hz, double rocof_hz_s, double thd_pct, double busbar_kv,
    double min_freq, double max_freq, double max_rocof, double max_thd
) noexcept {
    ics_guard::SynchrophasorSample sample{freq_hz, rocof_hz_s, thd_pct, busbar_kv};
    ics_guard::protocols::SynchrophasorLimits lim{min_freq, max_freq, max_rocof, max_thd};
    return static_cast<uint8_t>(ics_guard::protocols::SynchrophasorValidator::validate(sample, lim));
}

uint8_t bridge_eval_plant_cbf(
    const plant_state_t* st, const plant_control_t* ctrl,
    double max_temp_c, double max_vib, double max_press_psi, double alpha
) noexcept {
    ics_guard::defense::CbfSafetyLimits lim{max_temp_c, max_vib, max_press_psi, alpha};
    return static_cast<uint8_t>(ics_guard::defense::CbfSafetyGate::evaluate(*st, *ctrl, lim));
}

} // extern "C"