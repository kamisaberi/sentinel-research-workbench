#!/usr/bin/env python3
"""
prop04_xai_570_sensor_water/stage0_provision_scenario57.py
Derived from: Proposition 04 (Track 17: Sub-80 ns Isometric Residual XAI)
Stage 0: Provisions live digital twin scenario '57_dl_xai_water_dosing'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.157.0/24 loaded with ics-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "05_drinking_water_dosing_guard"
NEW_SCEN_NAME = "57_dl_xai_water_dosing"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_57() -> Path:
    logger = ExecutiveLogger(
        "CANDIDATE E (PROP 04 LIVE TWIN): SUB-80NS ISOMETRIC RESIDUAL XAI",
        "Derived from Proposition 04 (Track 17) | Scenario: 57_dl_xai_water_dosing"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 05_drinking_water_dosing_guard onto isolated subnet 10.240.157.0/24"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("05_drinking_water_dosing_guard", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.105.", "10.240.157.")
    yaml_text = yaml_text.replace(
        "Control Barrier Function interlock preventing chlorine/caustic soda overdosing.",
        "Live Digital Twin Sub-80ns Isometric Residual XAI Testbed (Candidate E / Base Prop 04)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.157.0/24 (Gateway: 10.240.157.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "05_drinking_water_dosing_guard"
            m_data["research_proposition"] = "prop04_xai_570_sensor_water (based on prop04)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_57()