#!/usr/bin/env python3
"""Stage 0: Provisions Scenario 74 ('74_dl_topological_cobot') on subnet 10.240.174.0/24."""
import json
import shutil
from pathlib import Path

CATALOG_DIR = Path("/home/kami/.sentinel/scenarios/catalog")
TEMPLATE_SCEN = CATALOG_DIR / "01_substation_busbar_trip"
NEW_SCEN_NAME = "74_dl_topological_cobot"
NEW_SCEN_DIR = CATALOG_DIR / NEW_SCEN_NAME


def main():
    print("=" * 80)
    print(" PROP 19 ENHANCED STAGE 0: PROVISIONING SCENARIO 74 IN CATALOG")
    print("=" * 80)
    if NEW_SCEN_DIR.exists():
        shutil.rmtree(NEW_SCEN_DIR)
    shutil.copytree(TEMPLATE_SCEN, NEW_SCEN_DIR)
    yp = NEW_SCEN_DIR / "scenario.yaml"
    yp.write_text(yp.read_text().replace("01_substation_busbar_trip", NEW_SCEN_NAME).replace("10.240.101.", "10.240.174."))
    mp = NEW_SCEN_DIR / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text())
            m.update({"name": NEW_SCEN_NAME, "slug": NEW_SCEN_NAME, "research_proposition": "prop19_topological_homology_cobot"})
            mp.write_text(json.dumps(m, indent=2))
        except Exception:
            pass
    print(f"  [OK] Provisioned: {NEW_SCEN_DIR} (Subnet 10.240.174.0/24 | motion-guard)")


if __name__ == "__main__":
    main()