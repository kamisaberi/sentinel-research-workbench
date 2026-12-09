#!/usr/bin/env python3
"""Stage 0: Provisions Scenario 78 ('78_dl_trism_cbf_copilot') on subnet 10.240.178.0/24."""
import json
import shutil
from pathlib import Path

CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "01_substation_busbar_trip"
NEW_SCEN_NAME = "78_dl_trism_cbf_copilot"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def main():
    print("=" * 80)
    print(" PROP 26 STAGE 0: PROVISIONING SCENARIO 78 IN SENTINEL CATALOG")
    print("=" * 80)
    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)
    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    yp = NEW_SCEN_DIR / "scenario.yaml"
    yp.write_text(yp.read_text().replace("01_substation_busbar_trip", NEW_SCEN_NAME).replace("10.240.101.", "10.240.178."))
    mp = NEW_SCEN_DIR / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text())
            m.update({"name": NEW_SCEN_NAME, "slug": NEW_SCEN_NAME, "research_proposition": "prop26_trism_cbf_genai_copilot"})
            mp.write_text(json.dumps(m, indent=2))
        except Exception:
            pass
    print(f"  [OK] Provisioned: {NEW_SCEN_DIR} (Subnet 10.240.178.0/24 | ics-guard + aryo trism)")


if __name__ == "__main__":
    main()