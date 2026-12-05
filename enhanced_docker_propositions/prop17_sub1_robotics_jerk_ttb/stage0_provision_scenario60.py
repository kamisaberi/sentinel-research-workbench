#!/usr/bin/env python3
"""
prop17_sub1_robotics_jerk_ttb/stage0_provision_scenario60.py
Subject #1 (Proposition 17 / Track 54): Collaborative & Surgical Robotics Kinematic Jerk Guard
Stage 0: Provisions live digital twin scenario '60_dl_survival_ttb_robotics'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.160.0/24 loaded with motion-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "28_cobot_iso13849_governor"
NEW_SCEN_NAME = "60_dl_survival_ttb_robotics"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_60() -> Path:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #1: COLLABORATIVE & SURGICAL ROBOTICS KINEMATIC JERK GUARD",
        "RK4 Trajectory Integration + Deep Survival TTB | Scenario: 60_dl_survival_ttb_robotics"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 28_cobot_iso13849_governor onto isolated subnet 10.240.160.0/24 (motion-guard)"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("28_cobot_iso13849_governor", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.128.", "10.240.160.")
    yaml_text = yaml_text.replace(
        "Non-IP EtherCAT (0x88A4) joint acceleration & Nagumo CBF workspace clamp.",
        "Live Digital Twin Deep Survival TTB & RK4 Kinematic Jerk Guard (Prop 17 Subject #1)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.160.0/24 (Gateway: 10.240.160.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "28_cobot_iso13849_governor"
            m_data["research_proposition"] = "prop17_sub1_robotics_jerk_ttb (based on prop17)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_60()