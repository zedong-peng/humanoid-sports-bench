"""Compare the five AFT score tables against the cells of the original eight PDF pages."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "standards/originals/us-army-aft-2025.pdf"
TABLE = ROOT / "standards/tables/aft_scores.csv"
AGES = tuple(range(17, 63, 5))
PAGE_EVENTS = ("mdl", "hrp", "sdc", "sdc", "plk", "plk", "run", "run")
PDF_DIGEST = "572ee5afe149add73e951c404ee2f120cd98a2746b2888746a6012009a7c366d"


def pdf_cells():
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != PDF_DIGEST:
        raise ValueError("The original differs from the registered 2025 scoring chart")
    document = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", str(ORIGINAL), "-"]))
    pages = document.findall(".//{*}page")
    cells, repeated = {}, 0
    for page_num, (event, page) in enumerate(zip(PAGE_EVENTS, pages), 1):
        words = [(w.text, (float(w.get("xMin")) + float(w.get("xMax"))) / 2,
                  (float(w.get("yMin")) + float(w.get("yMax"))) / 2) for w in page.findall("{*}word")]
        header_x, header_y = min((x, y) for label, x, y in words if label == "Points")
        marks = [(label, y) for label, x, y in words if label.isdigit() and abs(x-header_x) < 2 and y > header_y]
        for score, baseline in marks:
            line = sorted((x, label) for label, x, y in words if abs(y-baseline) < 1.5)
            if len(line) != 22 or line[0][1] != score or line[-1][1] != score:
                raise ValueError(f"Malformed score row on page {page_num} at {score} points")
            for i, (_, value) in enumerate(line[1:-1]):
                key = event, ("M","F")[i%2], AGES[i//2], int(score)
                if key in cells:
                    if cells[key][1] != value:
                        raise ValueError(f"Continuation page disagrees for {key}")
                    repeated += 1
                else:
                    cells[key] = page_num, value
    return cells, repeated


def audit():
    printed, repeated = pdf_cells()
    encoded = {}
    counted = Counter()
    with TABLE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for age in AGES:
                key = row["event"], row["sex"], age, int(row["points"])
                if key in encoded:
                    raise ValueError(f"Duplicate CSV cell for {key}")
                encoded[key] = int(row["pdf_page"]), row[str(age)] or "---"
                if row[str(age)]:
                    counted[row["event"]] += 1
    if printed.keys() != encoded.keys():
        raise ValueError("Different population of cells in the CSV and PDF")
    groups = defaultdict(list)
    for key in sorted(encoded):
        if encoded[key] != printed[key]:
            raise ValueError(f"Cell differs for {key}: PDF {printed[key]}, CSV {encoded[key]}")
        if printed[key][1] != "---":
            groups[key[:3]].append(key)
    rng = random.Random(20261202)
    sample = []
    for group in sorted(groups):
        for key in rng.sample(groups[group], math.ceil(len(groups[group])/10)):
            page, value = printed[key]
            sample.append([*key, page, value])
    return {"official_url": "https://www.army.mil/e2/downloads/rv7/aft/AFT_Scoring_Scales_250601.pdf",
            "pdf_sha256": PDF_DIGEST, "table_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
            "pages_checked": list(range(1,9)), "score_cells": len(encoded), "numeric_cells": sum(counted.values()),
            "numeric_cells_by_event": dict(counted), "printed_dashes": len(encoded)-sum(counted.values()),
            "identical_cells_repeated_across_page_breaks": repeated, "mismatches": 0,
            "numeric_spotcheck_strata": "event, sex/scale and minimum age",
            "sample_seed": 20261202, "spotchecked_numeric_cells": len(sample),
            "spotcheck_sha256": hashlib.sha256(json.dumps(sample, separators=(",", ":")).encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.write_text(json.dumps(result, indent=2)+"\n")
