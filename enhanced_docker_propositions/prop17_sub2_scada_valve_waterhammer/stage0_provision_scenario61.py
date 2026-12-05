#!/usr/bin/env python3
"""
prop17_sub2_scada_valve_waterhammer/stage0_provision_scenario61.py
Subject #2 (Proposition 17 / Track 54): High-Pressure SCADA Pipeline & Valve Water-Hammer Guard
Stage 0: Provisions live digital twin scenario '61_dl_survival_ttb_pipeline'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.161.0/24 loaded with ics-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "08_gas_pipeline_linebreak"
NEW_SCEN_NAME = "61_dl_survival_ttb_pipeline"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_61() -> Path:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #2: HIGH-PRESSURE SCADA PIPELINE & VALVE WATER-HAMMER GUARD",
        "RK4 Joukowsky Surge Integration + Deep Survival TTB | Scenario: 61_dl_survival_ttb_pipeline"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 08_gas_pipeline_linebreak onto isolated subnet 10.240.161.0/24 (ics-guard)"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("08_gas_pipeline_linebreak", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.108.", "10.240.161.")
    yaml_text = yaml_text.replace(
        "Joukowsky hydraulic water-hammer & compressor station SCADA defense.",
        "Live Digital Twin Deep Survival TTB & Joukowsky Water-Hammer Guard (Prop 17 Subject #2)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.161.0/24 (Gateway: 10.240.161.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "08_gas_pipeline_linebreak"
            m_data["research_proposition"] = "prop17_sub2_scada_valve_waterhammer (based on prop17)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_61()