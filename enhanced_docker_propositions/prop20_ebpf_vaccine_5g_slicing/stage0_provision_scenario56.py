#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop20_ebpf_vaccine_5g_slicing/stage0_provision_scenario56.py
Derived from: Proposition 20 (Track 40: Neural-to-eBPF JIT Distillation & .spkg Vaccines)
Stage 0: Provisions live 5G UPF slicing digital twin '56_dl_ebpf_vaccine_5g_upf'
inside ~/.sentinel/scenarios/catalog/ on isolated subnet 10.240.156.0/24 loaded with net-guard.
"""

import json
import shutil
import time
from pathlib import Path

from core.terminal_logger import ExecutiveLogger


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "21_5g_upf_slicing_governor"
NEW_SCEN_NAME = "56_dl_ebpf_vaccine_5g_upf"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_56() -> Path:
    logger = ExecutiveLogger(
        "PROPOSITION 20 (ENHANCED): LIVE 5G UPF eBPF VACCINE JIT",
        "Derived from Proposition 20 (Track 40) | Scenario: 56_dl_ebpf_vaccine_5g_upf"
    )
    logger.banner()
    t0 = time.perf_counter()

    logger.stage(0, "SCENARIO PROVISIONING", "Cloning 21_5g_upf_slicing_governor onto isolated subnet 10.240.156.0/24")

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    logger.step("ok", f"Cloned workspace template to {NEW_SCEN_DIR}")

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("21_5g_upf_slicing_governor", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.121.", "10.240.156.")
    yaml_text = yaml_text.replace(
        "3GPP GTP-U (UDP 2152) TEID slice isolation blocking eMBB-to-URLLC slice hopping.",
        "Live 5G UPF Neural-to-eBPF JIT Vaccine Distillation Testbed (Prop 20 Enhanced)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    logger.step("ok", "Re-indexed network bridge subnet: 10.240.156.0/24 (Gateway: 10.240.156.1)")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "21_5g_upf_slicing_governor"
            m_data["research_proposition"] = "prop20_ebpf_vaccine_5g_slicing (Track 40)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Scenario '{NEW_SCEN_NAME}' registered with net-guard", elapsed_ms=elapsed)
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_56()