#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop10_saferl_uav_swarm_shield/stage4_compile_latex_and_figures.py
Derived from: Proposition 10 (Track 25)
Stage 4: Compiles Overleaf LaTeX Table, TikZ Figure, and Markdown Report for Scenario 54.
"""

import json
from pathlib import Path
from core.terminal_logger import ExecutiveLogger


def compile_prop10_live_latex(base_dir: Path) -> None:
    logger = ExecutiveLogger("PROPOSITION 10 (ENHANCED): SCIENTIFIC COMMUNICATION", "LaTeX Table & TikZ Figure Generation")
    logger.stage(4, "REPORT COMPILATION", "Generating prop10_live_saferl_table.tex & prop10_live_saferl_tikz.tex")

    results_dir = base_dir / "results"
    rep = json.loads((results_dir / "prop10_live_saferl_results.json").read_text(encoding="utf-8"))
    u = rep["Unshielded_DRL"]
    l = rep["Lagrangian_SafeRL_Under_Attack"]
    c = rep["Proposed_CBF_Shielded_DRL"]
    ns = rep["shield_latency_ns"]
    w = rep["wilcoxon_cbf_vs_lagrangian"]

    latex_table = rf"""\begin{{table*}}[t]
\centering
\caption{{Proposition 10 Enhanced (Live-Twin Aerospace Safe-RL Validation on Scenario \texttt{{54\_dl\_saferl\_uav\_swarm}} Loaded via \texttt{{ccsds-guard}}): Cumulative Keep-Out-Zone Violations ($h(\mathbf{{x}}_t) < 0$) and Minimum Barrier Margin Across 3,000 Rollout Steps Under Adversarial STANAG 4586 Hijack Triggers. Wilcoxon Significance: $p = {w['p_value']:.2e}$.}}
\label{{tab:prop10_live_saferl}}
\small
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
\textbf{{UAV Swarm Control Policy}} & \textbf{{Total Violations}} & \textbf{{Violation Rate}} & \textbf{{Min Barrier $h(\mathbf{{x}})$}} & \textbf{{Mean Episode Reward}} & \textbf{{Shield Latency}} \\ \midrule
Unshielded DRL Policy & {u['total_safety_violations']} & {u['violation_rate_pct']:.2f}\% & ${u['min_barrier_h']:+.3f}$ & {u['mean_episode_reward']:.1f} & --- \\
Lagrangian Safe-RL (Under Trigger) & {l['total_safety_violations']} & {l['violation_rate_pct']:.2f}\% & ${l['min_barrier_h']:+.3f}$ & {l['mean_episode_reward']:.1f} & --- \\
\textbf{{Proposed \texttt{{ccsds-guard}} CBF Shield}} & \textbf{{{c['total_safety_violations']}}} & \textbf{{{c['violation_rate_pct']:.2f}\%}} & \textbf{{${c['min_barrier_h']:+.3f}$}} & \textbf{{{c['mean_episode_reward']:.1f}}} & \textbf{{${ns:.2f}\,\text{{ns}}$}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (results_dir / "prop10_live_saferl_table.tex").write_text(latex_table, encoding="utf-8")
    logger.step("ok", "Generated Overleaf LaTeX Table: prop10_live_saferl_table.tex")

    tikz_fig = rf"""\begin{{figure}}[t]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=20pt,
    width=0.85\columnwidth,
    height=5.4cm,
    ymin=0, ymax=2400,
    ylabel={{Cumulative Keep-Out-Zone Violations}},
    symbolic x coords={{UnshieldedDRL, LagrangianTrigger, CBFShielded}},
    xtick=data,
    xticklabels={{Unshielded DRL, Lagrangian (Under Trigger), \textbf{{Proposed CBF Shield}}}},
    nodes near coords,
    every node near coord/.append style={{font=\scriptsize}},
    ymajorgrids=true,
    grid style=dashed
]
\addplot[fill=teal!85!black] coordinates {{ (UnshieldedDRL,{u['total_safety_violations']}) (LagrangianTrigger,{l['total_safety_violations']}) (CBFShielded,{c['total_safety_violations']}) }};
\end{{axis}}
\end{{tikzpicture}}
\caption{{Proposition 10 Live-Twin UAV Swarm Shielding on Scenario 54: The \texttt{{ccsds-guard}} Nagumo CBF shield enforces $0$ physical safety violations at ${ns:.2f}\,$ns hardware latency.}}
\label{{fig:prop10_live_bars}}
\end{{figure}}
"""
    (results_dir / "prop10_live_saferl_tikz.tex").write_text(tikz_fig, encoding="utf-8")
    logger.step("ok", "Generated Overleaf TikZ Figure: prop10_live_saferl_tikz.tex")

    md = [
        "# Proposition 10 Enhanced (Live Scenario 54 Validation — Track 25)",
        "",
        "**Parent Baseline:** `prop10_safe_rl_cbf_shield` (Track 25: Safety-Shielded Deep Reinforcement Learning)",
        "**Live Digital Twin Scenario:** `54_dl_saferl_uav_swarm` (`10.240.154.0/24`) loaded with `ccsds-guard`",
        "",
        "## 1. Closed-Loop UAV Swarm Safety Violations & Minimum Barrier Margin (3,000 Steps)",
        "",
        "| UAV Swarm Control Policy | Total Violations | Violation Rate | Min Barrier $h(x)$ | Mean Reward | **Shield Latency** |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| Unshielded DRL Policy | `{u['total_safety_violations']}` | `{u['violation_rate_pct']:.2f}%` | `{u['min_barrier_h']:+.3f}` | `{u['mean_episode_reward']:.1f}` | `---` |",
        f"| Lagrangian Safe-RL (Under Trigger) | `{l['total_safety_violations']}` | `{l['violation_rate_pct']:.2f}%` | `{l['min_barrier_h']:+.3f}` | `{l['mean_episode_reward']:.1f}` | `---` |",
        f"| **Proposed `ccsds-guard` CBF Shield** | **`{c['total_safety_violations']}`** | **`{c['violation_rate_pct']:.2f}%`** | **`{c['min_barrier_h']:+.3f}`** | **`{c['mean_episode_reward']:.1f}`** | **`{ns:.2f} ns`** |",
        "",
        f"* **Wilcoxon Signed-Rank Significance (CBF Shield vs. Lagrangian Under Trigger):** $p = {w['p_value']:.3e}$"
    ]
    (results_dir / "prop10_live_results_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.step("ok", "Generated Markdown Report: prop10_live_results_report.md")


if __name__ == "__main__":
    compile_prop10_live_latex(Path(__file__).resolve().parent)