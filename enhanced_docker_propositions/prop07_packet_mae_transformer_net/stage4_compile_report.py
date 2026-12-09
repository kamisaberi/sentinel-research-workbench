#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 68 (Prop 07)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop07_enhanced_metrics.json").read_text())
    md = f"""# Proposition 07 Enhanced Live Twin Report — Scenario 68 (`Packet-MAE` Distillation)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Teacher Transformer F1:** `{m['teacher_f1']:.4f}` (`{m['teacher_us']:.2f} µs`)
* **Distilled Student + `net-guard` F1 / AUROC:** **`{m['student_f1']:.4f}`** / **`{m['student_auroc']:.4f}`** (`{m['student_us']:.2f} µs`, **`{m['speedup']:.1f}×` faster**)
* **Teacher–Student Agreement Fidelity:** **`{m['agreement_fidelity_pct']:.2f}%`**
"""
    (RES_DIR / "prop07_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop07_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()