#!/usr/bin/env python3
"""
core/terminal_logger.py
Executive Terminal Logging & Structured Reporting Framework for Research Workbenches.
Provides ANSI color tokens, boxed executive headers, aligned tabular formatters,
and sub-second execution timers without external UI dependencies.
"""

import sys
import time
from typing import List, Dict, Any, Optional

CYAN = "\033[38;2;0;229;255m"
EMERALD = "\033[38;2;0;255;163m"
AMBER = "\033[38;2;255;184;0m"
CRIMSON = "\033[38;2;255;51;102m"
SLATE = "\033[38;2;138;153;173m"
INK = "\033[38;2;240;244;248m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


class ExecutiveLogger:
    """Renders structured, double-bordered console headers, stage milestones, and tables."""

    def __init__(self, title: str, subtitle: Optional[str] = None):
        self.title = title
        self.subtitle = subtitle
        self.t_start = time.perf_counter()

    def banner(self) -> None:
        width = 82
        line = "═" * (width - 2)
        print(f"\n{CYAN}╔{line}╗{RESET}")
        print(f"{CYAN}║{BOLD}{INK}{self.title.center(width - 2)}{RESET}{CYAN}║")
        if self.subtitle:
            print(f"{CYAN}║{SLATE}{self.subtitle.center(width - 2)}{RESET}{CYAN}║")
        print(f"{CYAN}╚{line}╝{RESET}")

    @staticmethod
    def stage(stage_num: int, name: str, desc: str) -> None:
        print(f"\n{EMERALD}▶ [STAGE {stage_num:02d}] {BOLD}{INK}{name}{RESET}")
        print(f"  {SLATE}└─ {desc}{RESET}")

    @staticmethod
    def step(status: str, message: str, elapsed_ms: Optional[float] = None) -> None:
        badge = f"{EMERALD}[PASS]{RESET}" if status == "ok" else (
            f"{AMBER}[WAIT]{RESET}" if status == "wait" else (
                f"{CYAN}[INFO]{RESET}" if status == "info" else f"{CRIMSON}[FAIL]{RESET}"
            )
        )
        timer = f" {DIM}({elapsed_ms:.1f}ms){RESET}" if elapsed_ms is not None else ""
        print(f"    {badge} {INK}{message}{RESET}{timer}")

    @staticmethod
    def table(headers: List[str], rows: List[List[Any]], alignments: Optional[List[str]] = None) -> None:
        """Renders an aligned, clean ASCII/Unicode data table."""
        col_w = [len(h) for h in headers]
        str_rows = []
        for r in rows:
            s_row = [str(item) for item in r]
            str_rows.append(s_row)
            for idx, val in enumerate(s_row):
                if len(val) > col_w[idx]:
                    col_w[idx] = len(val)

        col_w = [w + 2 for w in col_w]
        align = alignments or ["left"] * len(headers)

        border = "+" + "+".join(["-" * w for w in col_w]) + "+"
        print(f"\n  {SLATE}{border}{RESET}")

        hdr_cells = []
        for idx, h in enumerate(headers):
            cell = h.center(col_w[idx]) if align[idx] == "center" else (
                h.rjust(col_w[idx] - 1) + " " if align[idx] == "right" else " " + h.ljust(col_w[idx] - 1)
            )
            hdr_cells.append(f"{BOLD}{CYAN}{cell}{RESET}")
        print(f"  {SLATE}|{RESET}" + f"{SLATE}|{RESET}".join(hdr_cells) + f"{SLATE}|{RESET}")
        print(f"  {SLATE}{border}{RESET}")

        for r in str_rows:
            r_cells = []
            for idx, val in enumerate(r):
                c = val.center(col_w[idx]) if align[idx] == "center" else (
                    val.rjust(col_w[idx] - 1) + " " if align[idx] == "right" else " " + val.ljust(col_w[idx] - 1)
                )
                r_cells.append(c)
            print(f"  {SLATE}|{RESET}" + f"{SLATE}|{RESET}".join(r_cells) + f"{SLATE}|{RESET}")

        print(f"  {SLATE}{border}{RESET}")

    def summary(self) -> None:
        elapsed = time.perf_counter() - self.t_start
        print(f"\n{EMERALD}{'─' * 82}{RESET}")
        print(f"{EMERALD}✔ {BOLD}{INK}PIPELINE EXECUTION COMPLETED SUCCESSFULLY{RESET} {DIM}(Total Duration: {elapsed:.2f}s){RESET}")
        print(f"{EMERALD}{'─' * 82}{RESET}\n")