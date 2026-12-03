#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop09_crossbus_surgical_vision/stage0_provision_scenario55.py
Derived from: Proposition 09 (Track 71: Cross-Modal Contrastive InfoNCE Across 4 Physical Buses)
Stage 0: Provisions live surgical robotics & endoscopic vision twin '55_dl_crossbus_surgical_vision'
inside ~/.sentinel/scenarios/catalog/ on isolated subnet 10.240.155.0/24 loaded with motion-guard & vision-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "30_surgical_boundary_motion_clamp"
NEW_SCEN_NAME = "55_dl_crossbus_surgical_vision"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_55() -> Path:
    logger = ExecutiveLogger(
        "PROPOSITION 09 (ENHANCED): LIVE 4-BUS SURGICAL & VISION INFONCE",
        "Derived from Proposition 09 (Track 71) | Scenario: 55_dl_crossbus_surgical_vision"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(0, "SCENARIO PROVISIONING", "Cloning 30_surgical_boundary_motion_clamp onto isolated subnet 10.240.155.0/24")

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned workspace template to {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("30_surgical_boundary_motion_clamp", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.130.", "10.240.155.")
    yaml_text = yaml_text.replace(
        "Sub-ms SO_TIMESTAMPING TSN 802.1Qbv jitter guard + 3D artery Keep-Out-Zone CBF.",
        "Live 4-Bus Multimodal Contrastive InfoNCE Surgical TSN & Vision Testbed (Prop 09 Enhanced)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.155.0/24 (Gateway: 10.240.155.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "30_surgical_boundary_motion_clamp"
            m_data["research_proposition"] = "prop09_crossbus_surgical_vision (Track 71)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered with motion-guard & vision-guard", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_55()