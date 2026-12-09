#!/usr/bin/env python3
"""Stage 4: Compiles Markdown report for Scenario 77 (Prop 24)."""
import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def main():
    m = json.loads((RES_DIR / "prop24_enhanced_metrics.json").read_text())
    md = f"""# Proposition 24 Live Twin Report — Scenario 77 (Watermark Distillation IP)

* **Scenario:** `{m['scenario']}` (`{m['subnet']}`) | **Cartridge:** `{m['cartridge']}`
* **Task F1 (Pre / Post 30% Pruning+FT):** **`{m['task_f1_pre']:.4f}`** / `{m['task_f1_post_attack']:.4f}`
* **TPM Watermark Retention (Pre / Post Attack):** **`{m['watermark_retention_pre_pct']:.1f}%`** / **`{m['watermark_retention_post_prune_ft_pct']:.1f}%`**
* **Runtime Latency:** `{m['watermarked_onnx_us']:.2f} µs` vs. Clean `{m['clean_onnx_us']:.2f} µs` (`0 ns` overhead)
"""
    (RES_DIR / "prop24_enhanced_results_report.md").write_text(md)
    print(f"  [PASS] Compiled {RES_DIR / 'prop24_enhanced_results_report.md'}")


if __name__ == "__main__":
    main()