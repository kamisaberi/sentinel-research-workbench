#!/usr/bin/env python3
"""
prop17_survival_tbreach_bess/stage0_provision_scenario59.py
Derived from: Proposition 17 (Track 54: Deep Survival Analysis & TTB Hazard Forecasting)
Stage 0: Provisions live digital twin scenario '59_dl_survival_ttb_bess'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.159.0/24 loaded with ics-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "03_bess_thermal_runaway"
NEW_SCEN_NAME = "59_dl_survival_ttb_bess"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_59() -> Path:
    logger = ExecutiveLogger(
        "PROPOSITION 17 (LIVE TWIN): DEEP SURVIVAL & T_BREACH HAZARD FORECASTING",
        "Derived from Proposition 17 (Track 54) | Scenario: 59_dl_survival_ttb_bess"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 03_bess_thermal_runaway onto isolated subnet 10.240.159.0/24"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("03_bess_thermal_runaway", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.103.", "10.240.159.")
    yaml_text = yaml_text.replace(
        "Cross-modal lithium-ion cell impedance vs thermal runaway early warning.",
        "Live Digital Twin Deep Survival Analysis & T_breach Hazard Forecasting (Prop 17)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.159.0/24 (Gateway: 10.240.159.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "03_bess_thermal_runaway"
            m_data["research_proposition"] = "prop17_survival_tbreach_bess (based on prop17)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_59()