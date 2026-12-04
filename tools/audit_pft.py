"""Check a reproducible 10% stratified sample against the full original Marine PDF."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import subprocess
from collections import defaultdict
from itertools import combinations

from tools.import_pft import AGES, ROOT, TABLE, number


def printed_cells(pdf):
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8")
    cells = {}
    pages = text.split("\f")
    for page_no in (34, 35, 36, 39, *range(40, 49)):
        lines = pages[page_no-1].splitlines()
        if page_no == 39:
            for line in lines:
                values = line.split()
                if values and re.fullmatch(r"\d:\d{2}", values[0]):
                    for raw, pts in zip(values[::2], values[1::2], strict=True):
                        cells[page_no, "all", "all", number(raw)] = int(pts)
            continue
        end_summary = max(i for i,l in enumerate(lines) if "Min Pts" in l or "Max Pts" in l)
        header = [l for l in lines if "17-20" in l][-1]
        centers = [(m.start()+m.end()-1)/2 for m in re.finditer(r"\d\d-\d\d|51\+", header)]
        if len(centers) != 16:
            raise ValueError(f"Incomplete table header on {page_no}")
        for line in lines[end_summary+1:]:
            if not line.strip() or not re.fullmatch(r"[\s\d:]+", line):
                continue
            words = [((m.start()+m.end()-1)/2, m[0]) for m in re.finditer(r"\S+", line)]
            for side in (0, 1):
                cols = centers[8*side:8*side+8]
                gap = cols[1]-cols[0]
                cut = cols[0]-gap*.5
                observed = [(x,v) for x,v in words if cut <= x <= cols[-1]+gap*.56]
                if not observed:
                    continue
                raws = [v for x,v in words if cols[0]-1.8*gap < x < cut]
                if len(raws) != 1:
                    raise ValueError(f"Ambiguous raw row on {page_no}: {line}")
                # The character layout occasionally packs adjacent three-digit entries.
                # Assign printed values to distinct, left-to-right age columns.
                layouts = combinations(range(8), len(observed))
                assignment = min(layouts, key=lambda indices: sum(
                    (cols[j] - x)**2 for j,(x,_) in zip(indices,observed)))
                for idx,(_,v) in zip(assignment, observed):
                    cells[page_no,("M","F")[side],AGES[idx],number(raws[0])] = int(v)
    return cells


def audit(pdf, table=TABLE):
    reference = printed_cells(pdf)
    groups = defaultdict(list)
    with table.open() as f:
        for row in csv.DictReader(f):
            groups[row["event"],row["sex"],row["age_group"]].append(row)
    rng = random.Random(20261202)
    checked = []
    for group, rows in sorted(groups.items()):
        for row in rng.sample(rows, math.ceil(len(rows)/10)):
            key = int(row["pdf_page"]),row["sex"],row["age_group"],int(row["raw"])
            points = reference.get(key)
            if points != int(row["points"]):
                raise ValueError(f"Source disagrees for {group} {key}: {points} vs {row['points']}")
            checked.append([*key,points])
    return {"table_cells": sum(map(len,groups.values())), "sampled_cells": len(checked),
            "sampling": "ceil(10% per event/sex/age group), random seed 20261202",
            "method": "Full original PDF character-layout extraction vs chapter-extract word-coordinate transcription",
            "original_sha256": sha256(pdf.read_bytes()).hexdigest(),
            "table_sha256": sha256(table.read_bytes()).hexdigest(),
            "checked_cell_sha256": sha256(json.dumps(checked).encode()).hexdigest(),
            "mismatches": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    print(json.dumps(audit(parser.parse_args().original),indent=2))
