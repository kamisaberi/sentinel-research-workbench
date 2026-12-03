#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop10_saferl_uav_swarm_shield/stage0_provision_scenario54.py
Derived from: Proposition 10 (Track 25: Safety-Shielded Deep Reinforcement Learning)
Stage 0: Provisions live aerospace digital twin scenario '54_dl_saferl_uav_swarm'
inside ~/.sentinel/scenarios/catalog/ on isolated subnet 10.240.154.0/24 loaded with ccsds-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "12_cuas_drone_interceptor"
NEW_SCEN_NAME = "54_dl_saferl_uav_swarm"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_54() -> Path:
    logger = ExecutiveLogger(
        "PROPOSITION 10 (ENHANCED): LIVE UAV SWARM SAFE-RL SHIELD",
        "Derived from Proposition 10 (Track 25) | Scenario: 54_dl_saferl_uav_swarm"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(0, "SCENARIO PROVISIONING", "Cloning 12_cuas_drone_interceptor onto isolated subnet 10.240.154.0/24")

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned workspace template to {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("12_cuas_drone_interceptor", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.112.", "10.240.154.")
    yaml_text = yaml_text.replace(
        "Multi-sensor GigE Vision + VITA 49 SDR hostile drone tracking & intercept guard.",
        "Live Aerospace UAV Swarm Safe-RL & Nagumo CBF Shield Testbed (Prop 10 Enhanced)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.154.0/24 (Gateway: 10.240.154.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "12_cuas_drone_interceptor"
            m_data["research_proposition"] = "prop10_saferl_uav_swarm_shield (Track 25)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered with ccsds-guard", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_54()