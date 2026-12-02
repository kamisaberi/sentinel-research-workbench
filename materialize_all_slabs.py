#!/usr/bin/env python3
"""
/home/kami/sentinel-research-workbench/materialize_all_slabs.py
Converts all 82 bootstrapped .csv telemetry corpora across prop01..prop20 into
authentic binary .slab (Magic 0x534C4142 'SLAB') tensor vaults and updates README.md.
"""

import csv
import struct
from pathlib import Path
from compile_master_20prop_summary import build_master_readme


def convert_csv_to_binary_slab(csv_path: Path, slab_path: Path) -> int:
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    if len(reader) < 2:
        return 0
    rows = reader[1:]
    n_records = len(rows)
    n_channels = 16

    with open(slab_path, "wb") as out:
        # 32-byte SLAB Header: Magic 'SLAB' (0x42414C53 LE), Version=2, NumRecords, NumChannels=16, Dim1=1, Dim2=1, Dim3=1, Reserved=0
        out.write(struct.pack("<4sIIIIIII", b"SLAB", 2, n_records, n_channels, 1, 1, 1, 0))
        for r in rows:
            ts_ns = int(float(r[0]))
            feats = [float(x) for x in r[1:17]]
            lbl = int(float(r[17])) if len(r) > 17 else 0
            out.write(struct.pack("<QII", ts_ns, lbl, n_channels * 4))
            out.write(struct.pack(f"<{n_channels}f", *feats))

    return slab_path.stat().st_size


if __name__ == "__main__":
    wb = Path("/home/kami/sentinel-research-workbench")
    csv_files = sorted(wb.rglob("*.csv"))
    total_bytes = 0
    for c_path in csv_files:
        s_path = c_path.with_suffix(".slab")
        total_bytes += convert_csv_to_binary_slab(c_path, s_path)
    print(f"[OK] Materialized {len(csv_files)} binary .slab (0x534C4142) vaults ({total_bytes:,} bytes).")
    build_master_readme()