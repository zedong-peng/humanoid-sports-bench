"""Transcribe Marine PFT table cells with their original printed coordinates."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET


AGES = ["17-20", "21-25", "26-30", "31-35", "36-40", "41-45", "46-50", "51+"]
ROOT = Path(__file__).resolve().parents[1]
EXTRACT = ROOT / "standards/originals/usmc-pft-ch5-pages-25-48.pdf"
TABLE = ROOT / "standards/tables/usmc_pft.csv"
EVENTS = {34: "pullup", 35: "pushup", 36: "pushup", 40: "run3mi", 41: "run3mi",
          42: "run3mi", 43: "run3mi_altitude", 44: "run3mi_altitude",
          45: "row5k", 46: "row5k", 47: "row5k_altitude", 48: "row5k_altitude"}
NUMBERS = {"pullup": "2-2", "pushup": "2-2", "plank": "2-4", "run3mi": "2-5",
           "run3mi_altitude": "2-6", "row5k": "2-7", "row5k_altitude": "2-8"}


def page_lines(pdf, page):
    xml = subprocess.check_output(["pdftotext", "-bbox", "-f", str(page), "-l", str(page),
                                   str(pdf), "-"])
    words = [(float(w.attrib["yMin"]), (float(w.attrib["xMin"]) + float(w.attrib["xMax"]))/2,
              w.text or "") for w in ET.fromstring(xml).iter() if w.tag.endswith("}word")]
    result = []
    for y, x, value in sorted(words):
        if not result or y - result[-1][0] > 1.3:
            result.append((y, []))
        result[-1][1].append((x, value))
    return [(y, sorted(line)) for y, line in result]


def number(raw):
    if ":" in raw:
        m, s = raw.split(":")
        return 60*int(m) + int(s)
    return int(raw)


def parse_page(pdf, page, event):
    lines = page_lines(pdf, page-24)
    if event == "plank":
        for _, line in lines:
            values = [w for _, w in line]
            if values and re.fullmatch(r"\d:\d{2}", values[0]):
                for t, points in zip(values[::2], values[1::2], strict=True):
                    yield [event, "all", "all", number(t), "s", int(points), NUMBERS[event], page]
        return
    headers = [(y, [(x, w) for x, w in line if w in AGES]) for y, line in lines]
    candidates = [(y, header) for y, header in headers if len(header) in (8, 16)]
    y_head, header = candidates[-1]
    halves = len(header)//8
    # Continued pages have one age heading above the Max/Min summary. Skip that summary.
    last_summary = max(y for y, line in lines if any(w in ("Min", "Max") for _, w in line))
    for y, line in lines:
        if y <= max(y_head, last_summary) + 1 or not all(
                re.fullmatch(r"\d+(?::\d{2})?", w) for _, w in line):
            continue
        for side in range(halves):
            centers = [x for x, _ in header[side*8:(side+1)*8]]
            spacing = centers[1] - centers[0]
            limits = [centers[0] - spacing*.5,
                      *[(a+b)/2 for a,b in zip(centers, centers[1:])],
                      centers[-1] + spacing*.52]
            raw_words = [w for x,w in line if centers[0]-1.65*spacing < x < limits[0]]
            scores = [(x,w) for x,w in line if limits[0] <= x <= limits[-1]]
            if not scores:
                continue
            if len(raw_words) != 1:
                raise ValueError(f"No unique raw outcome on PDF page {page}, y={y}: {line}")
            raw = number(raw_words[0])
            for x, value in scores:
                col = next(i for i in range(8) if limits[i] <= x <= limits[i+1])
                yield [event, ("M", "F")[side], AGES[col], raw,
                       "reps" if event in ("pushup", "pullup") else "s",
                       int(value), NUMBERS[event], page]


def write_table(pdf=EXTRACT, output=TABLE):
    rows = []
    for page, event in sorted({**EVENTS, 39: "plank"}.items()):
        rows.extend(parse_page(pdf, page, event))
    keys = [(r[0],r[1],r[2],r[3]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate raw outcome for one event and demographic")
    rows.sort(key=lambda r: (r[0],r[1],r[2],r[3]))
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["event", "sex", "age_group", "raw", "unit", "points", "table", "pdf_page"])
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=EXTRACT)
    parser.add_argument("--output", type=Path, default=TABLE)
    options = parser.parse_args()
    print(f"{write_table(options.pdf, options.output)} Marine PFT scoring cells")
