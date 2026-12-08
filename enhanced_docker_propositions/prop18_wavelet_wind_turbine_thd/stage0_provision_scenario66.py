#!/usr/bin/env python3
"""Stage 0: Provisions Scenario 66 ('66_dl_wavelet_wind_thd') on subnet 10.240.166.0/24."""
import json
import shutil
from pathlib import Path

CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "01_substation_busbar_trip"
NEW_SCEN_NAME = "66_dl_wavelet_wind_thd"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def provision_scenario_66() -> Path:
    print("=" * 80)
    print(" PROP 18 ENHANCED STAGE 0: PROVISIONING SCENARIO 66 IN CATALOG")
    print("=" * 80)
    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)
    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)

    yaml_path = NEW_SCEN_DIR / "scenario.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("01_substation_busbar_trip", NEW_SCEN_NAME)
    yaml_text = yaml_text.replace("10.240.101.", "10.240.166.")
    yaml_path.write_text(yaml_text, encoding="utf-8")

    manifest_path = NEW_SCEN_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            m["name"] = NEW_SCEN_NAME
            m["slug"] = NEW_SCEN_NAME
            m["derived_from"] = "01_substation_busbar_trip"
            m["research_proposition"] = "prop18_wavelet_wind_turbine_thd (Scenario 66)"
            manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
        except Exception:
            pass

    print(f"  [OK] Provisioned: {NEW_SCEN_DIR} (Subnet 10.240.166.0/24 | ics-guard)")
    return NEW_SCEN_DIR


if __name__ == "__main__":
    provision_scenario_66()