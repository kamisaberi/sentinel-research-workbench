#!/usr/bin/env python3
"""
prop17_sub3_aerospace_uav_ttb/stage0_provision_scenario62.py
Subject #3 (Proposition 17 / Track 54): Autonomous UAV Swarm & Planetary Rover Collision/Slip Guard
Stage 0: Provisions live digital twin scenario '62_dl_survival_ttb_uav_rover'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.162.0/24 loaded with ccsds-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "18_planetary_rover_slip_hazard"
NEW_SCEN_NAME = "62_dl_survival_ttb_uav_rover"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_62() -> Path:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #3: AEROSPACE UAV SWARM & PLANETARY ROVER SLIP/COLLISION GUARD",
        "RK4 Burckhardt Attitude/Slip Integration + Deep Survival TTB | Scenario: 62_dl_survival_ttb_uav_rover"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 18_planetary_rover_slip_hazard onto isolated subnet 10.240.162.0/24 (ccsds-guard)"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("18_planetary_rover_slip_hazard", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.118.", "10.240.162.")
    yaml_text = yaml_text.replace(
        "Burckhardt granular-soil wheel slip RK4 ODE & tipping-angle Nagumo CBF.",
        "Live Digital Twin Deep Survival TTB & RK4 Aerospace Attitude/Slip Guard (Prop 17 Subject #3)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.162.0/24 (Gateway: 10.240.162.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "18_planetary_rover_slip_hazard"
            m_data["research_proposition"] = "prop17_sub3_aerospace_uav_ttb (based on prop17)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_62()