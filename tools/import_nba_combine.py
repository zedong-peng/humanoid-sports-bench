"""Freeze season-specific NBA Combine histograms and verify the league's two published result tables."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "standards/nba-cohort-files.json"
DRILLS = {"standing_vertical_leap": ("in", "higher"), "max_vertical_leap": ("in", "higher"),
          "lane_agility_time": ("s", "lower"), "modified_lane_agility_time": ("s", "lower"),
          "three_quarter_sprint": ("s", "lower")}


def release_rows(folder, name, season, sources):
    import pyarrow.parquet as pq

    fname = f"{name}_{season}.parquet"
    path = folder / fname
    source = sources[fname]
    if path.stat().st_size != source["size"] or "sha256:"+hashlib.sha256(path.read_bytes()).hexdigest() != source["digest"]:
        raise ValueError(f"Unregistered input {fname}")
    rows = pq.read_table(path, columns=["season", "player_id", *DRILLS]).to_pylist()
    by_id = {r["player_id"]:r for r in rows}
    if len(rows) != len(by_id) or None in by_id or any(r["season"] != season for r in rows):
        raise ValueError(f"Invalid season or duplicate player in {fname}")
    return by_id


def build(folder, output, audit):
    manifest = json.loads(MANIFEST.read_bytes())
    sources = {item["name"]:item for item in manifest["files"]}
    counts = {}
    player_years = 0
    sample_count = 0
    digest = hashlib.sha256()
    rng = random.Random(20261202)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draft_year", "event", "unit", "better", "raw", "count"])
        for season in range(2001,2028):
            year = season-1
            drills = release_rows(folder,"draftcombinedrillresults",season,sources)
            stats = release_rows(folder,"draftcombinestats",season,sources)
            if set(drills) != set(stats):
                raise ValueError(f"The NBA result tables disagree on player IDs in {year}")
            player_years += len(drills)
            counts[year] = {}
            for field, (unit, better) in DRILLS.items():
                values = []
                for player_id in sorted(drills):
                    value = drills[player_id][field]
                    if value != stats[player_id][field]:
                        raise ValueError(f"NBA Stats tables differ at {year}, {player_id}, {field}")
                    if value is None:
                        continue
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Unresolved drill value at {year}, {player_id}, {field}")
                    values.append((player_id,value))
                counts[year][field] = len(values)
                for raw, n in sorted(Counter(x[1] for x in values).items()):
                    writer.writerow([year, field, unit, better, format(raw,"g"), n])
                sampled = sorted(rng.sample(values, math.ceil(len(values)/10)))
                for player_id, raw in sampled:
                    digest.update(f"{year},{field},{player_id},{raw:g}\n".encode())
                sample_count += len(sampled)
    totals = {field:sum(year[field] for year in counts.values()) for field in DRILLS}
    result = {"source_manifest_sha256":hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "table_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
              "calendar_years":[min(counts),max(counts)], "player_years":player_years,
              "counts_by_draft_year":counts, "nonmissing":totals, "checked_numeric_cells":sum(totals.values()),
              "stratified_10pct_sample":sample_count, "sample_seed":20261202,
              "sample_sha256":digest.hexdigest(), "mismatches":0,
              "population":"Official NBA Combine participants by draft calendar year, as archived by hoopR. Keep years separate; 2020 used local NBA team facilities.",
              "comparison":"DraftCombineDrillResults and DraftCombineStats from the same NBA reporting system."}
    audit.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","output","audit"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    build(args.folder,args.output,args.audit)
