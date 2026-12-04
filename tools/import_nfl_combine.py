"""Freeze event histograms from the public nflverse Combine release and audit against Parquet."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

CSV_SHA = "5648886b1bb9de8a0c42b05ee7b1d9cbe58897676caaa2f6a4a3d3c9228235bb"
PARQUET_SHA = "1b6c48a0b56e515b043dd678ea38a2e6ae83cb9de488e6a0a89f8b2f980bf2cf"
EVENTS = {"forty": ("s", "lower"), "bench": ("reps", "higher"), "vertical": ("in", "higher"),
          "broad_jump": ("in", "higher"), "cone": ("s", "lower"), "shuttle": ("s", "lower")}


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected release digest for {path.name}")


def build(original, alternate, table, audit):
    import pyarrow.parquet as pq

    verify(original, CSV_SHA)
    verify(alternate, PARQUET_SHA)
    with original.open(newline="", encoding="utf-8-sig") as source:
        raw = list(csv.DictReader(source))
    other = pq.read_table(alternate).to_pylist()
    if len(raw) != len(other):
        raise ValueError("The CSV and Parquet releases disagree on row count")
    cohort = [i for i, row in enumerate(raw) if 2000 <= int(row["season"]) <= 2026 and row["season"] != "2021"]
    counts, checked, sample_digests = {}, {}, {}
    rng = random.Random(20261202)
    with table.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("event", "unit", "better", "raw", "count"))
        for event, (unit, better) in EVENTS.items():
            rows = [i for i in cohort if raw[i][event] != ""]
            histogram = Counter(Decimal(raw[i][event]) for i in rows)
            for raw_value, n in sorted(histogram.items()):
                out.writerow((event, unit, better, raw_value, n))
            sampled = sorted(rng.sample(rows, math.ceil(0.10 * len(rows))))
            sample_digest = hashlib.sha256()
            for i in sampled:
                first, second = raw[i], other[i]
                if (int(first["season"]) != second["season"] or first["player_name"] != second["player_name"]
                        or Decimal(str(second[event])) != Decimal(first[event])):
                    raise ValueError(f"CSV/Parquet mismatch at original data row {i + 1}, {event}")
                sample_digest.update(f"{i+1},{event},{first[event]}\n".encode())
            counts[event], checked[event] = len(rows), len(sampled)
            sample_digests[event] = sample_digest.hexdigest()
    audit.write_text(json.dumps({
        "population": "nflverse/PFR player-year records, all positions, 2000–2026 except 2021",
        "source_csv": "https://github.com/nflverse/nflverse-data/releases/download/combine/combine.csv",
        "source_csv_sha256": CSV_SHA, "source_parquet_sha256": PARQUET_SHA,
        "raw_rows": len(raw), "cohort_rows": len(cohort), "nonmissing": counts,
        "sampling_seed": 20261202, "sampled_cells": checked, "sample_sha256": sample_digests,
        "mismatches": 0, "scope": "same publisher, two serializations; individual site of testing is unavailable",
        "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
    }, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "alternate", "table", "audit"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.original, args.alternate, args.table, args.audit)
