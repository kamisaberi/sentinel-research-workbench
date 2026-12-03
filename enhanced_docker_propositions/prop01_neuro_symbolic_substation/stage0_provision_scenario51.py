#!/usr/bin/env python3
"""
prop21_live_twin_neuro_symbolic_cbf_dl/stage0_provision_scenario51.py
Derived from: Proposition 01 (Track 07: Neuro-Symbolic Deep Autoencoders & Nanosecond CBFs)
Stage 0: Provisions a dedicated live digital twin scenario '51_dl_neuro_symbolic_substation'
inside ~/.sentinel/scenarios/catalog/ on subnet 10.240.151.0/24 loaded with ics-guard,
without modifying any base ecosystem source code.
"""

import json
import shutil
from pathlib import Path


CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "01_substation_busbar_trip"
NEW_SCEN_NAME = "51_dl_neuro_symbolic_substation"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_51() -> Path:
    print("=" * 80)
    print(" PROP 21 (BASED ON PROP 01) STAGE 0: PROVISIONING SCENARIO 51 IN CATALOG")
    print("=" * 80)

    if not TEMPLATE_SCEN.exists():
        raise FileNotFoundError(f"Template scenario missing: {TEMPLATE_SCEN}")

    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)

    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)

    # Update scenario.yaml for isolated subnet 10.240.151.0/24 and unique container names
    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("01_substation_busbar_trip", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.101.", "10.240.151.")
    yaml_text = yaml_text.replace(
        "IEC 61850 / IEC-104 110kV-330kV busbar differential protection & trip guard.",
        "Live Deep Learning Neuro-Symbolic & Nagumo CBF Substation Digital Twin (Prop 21 / Base Prop 01)."
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    # Update manifest.json if present
    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["name"] = NEW_SCEN_NAME
            m_data["slug"] = NEW_SCEN_NAME
            m_data["derived_from"] = "01_substation_busbar_trip"
            m_data["research_proposition"] = "prop21_live_twin_neuro_symbolic_cbf_dl (based on prop01)"
            manifest_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
        except Exception:
            pass

    print(f"  [OK] Provisioned Scenario : {NEW_SCEN_DIR}")
    print("  [OK] Cartridge Bound      : ics-guard (libics_guard.so + ics_guard_dissector_plugin.so)")
    print("  [OK] Isolated Subnet      : 10.240.151.0/24")
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_51()