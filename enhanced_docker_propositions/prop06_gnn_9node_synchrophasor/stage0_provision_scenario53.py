#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop06_gnn_9node_synchrophasor/stage0_provision_scenario53.py
Derived from: Proposition 06 (Track 13: Spatio-Temporal Graph Deep Learning)
Stage 0: Provisions live digital twin scenario '53_dl_gnn_9node_synchrophasor'
inside ~/.sentinel/scenarios/catalog/ on isolated subnet 10.240.153.0/24 loaded with ics-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "02_synchrophasor_grid_stability"
NEW_SCEN_NAME = "53_dl_gnn_9node_synchrophasor"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_53() -> Path:
    logger = ExecutiveLogger(
        "PROPOSITION 06 (ENHANCED): LIVE 9-NODE GRAPH-SENTINEL",
        "Derived from Proposition 06 (Track 13) | Scenario: 53_dl_gnn_9node_synchrophasor"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(0, "SCENARIO PROVISIONING", "Cloning 02_synchrophasor_grid_stability onto isolated subnet 10.240.153.0/24")

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned workspace template to {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("02_synchrophasor_grid_stability", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.102.", "10.240.153.")
    yaml_text = yaml_text.replace(
        "IEEE C37.118.2 PMU frequency, ROCOF & harmonic stability governor.",
        "Live 9-Node Digital Twin Spatio-Temporal Graph-Sentinel Synchrophasor Testbed (Prop 06 Enhanced)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.153.0/24 (Gateway: 10.240.153.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "02_synchrophasor_grid_stability"
            m_data["research_proposition"] = "prop06_gnn_9node_synchrophasor (Track 13)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered in catalog", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_53()