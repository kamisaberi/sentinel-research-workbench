#!/usr/bin/env python3
"""
prop17_sub4_universal_cps_actuators/stage0_provision_scenario63.py
Subject #4 (Proposition 17 / Track 54): Universal Multi-Domain Heavy-Machinery & CPS Actuator Guard
Stage 0: Provisions live digital twin scenario '63_dl_survival_ttb_universal_cps'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.163.0/24.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "30_surgical_boundary_motion_clamp"
NEW_SCEN_NAME = "63_dl_survival_ttb_universal_cps"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_63() -> Path:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #4: UNIVERSAL MULTI-DOMAIN HEAVY-MACHINERY & ACTUATOR GUARD",
        "Surgical Robots + 400T Haul Trucks + Penstock Valves + UAVs | Scenario: 63_dl_survival_ttb_universal_cps"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 30_surgical_boundary_motion_clamp onto isolated subnet 10.240.163.0/24"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("30_surgical_boundary_motion_clamp", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.130.", "10.240.163.")
    yaml_text = yaml_text.replace(
        "Sub-ms SO_TIMESTAMPING TSN 802.1Qbv jitter guard + 3D artery Keep-Out-Zone CBF.",
        "Live Digital Twin Universal Multi-Domain Heavy-Machinery & RK4 TTB Guard (Prop 17 Subject #4)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.163.0/24 (Gateway: 10.240.163.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "30_surgical_boundary_motion_clamp"
            m_data["research_proposition"] = "prop17_sub4_universal_cps_actuators (based on prop17)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_63()