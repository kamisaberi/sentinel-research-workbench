#!/usr/bin/env python3
"""
prop05_shannon_ood_honeynet_scada/stage0_provision_scenario58.py
Derived from: Proposition 05 (Track 23: Normalized Shannon Entropy OOD Zero-Day Triage)
Stage 0: Provisions live digital twin scenario '58_dl_shannon_ood_honeynet'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.158.0/24 loaded with ics-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "01_substation_busbar_trip"
NEW_SCEN_NAME = "58_dl_shannon_ood_honeynet"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_58() -> Path:
    logger = ExecutiveLogger(
        "CANDIDATE F (PROP 05 LIVE TWIN): SHANNON ENTROPY OOD & HONEYNET TRIAGE",
        "Derived from Proposition 05 (Track 23) | Scenario: 58_dl_shannon_ood_honeynet"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(
        0,
        "SCENARIO PROVISIONING",
        "Cloning 01_substation_busbar_trip onto isolated subnet 10.240.158.0/24"
    )

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned scenario template into {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("01_substation_busbar_trip", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.101.", "10.240.158.")
    yaml_text = yaml_text.replace(
        "IEC 61850 / IEC-104 110kV-330kV busbar differential protection & trip guard.",
        "Live Digital Twin Shannon Entropy OOD Zero-Day & HoneyNet Triage (Candidate F / Base Prop 05)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.158.0/24 (Gateway: 10.240.158.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "01_substation_busbar_trip"
            m_data["research_proposition"] = "prop05_shannon_ood_honeynet_scada (based on prop05)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_58()