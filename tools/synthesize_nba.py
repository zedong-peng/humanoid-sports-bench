"""Generate six bounded NBA rulings and evaluate the frozen selection on held-out examples."""
import argparse
import json
from pathlib import Path

from tools.synthesize_nfl import audit, predict

ROOT = Path(__file__).resolve().parents[1]
CLAUSES = ROOT / "standards/synthesis/nba-clauses.json"
HOLDOUT = ROOT / "standards/synthesis/nba-holdout.json"


def execute(field,op,inputs):
    if field=="standing":
        reach,tap = inputs
        return {"tap":tap,"gain":tap-reach,"reach":reach}[op]
    if field=="maximum":
        feet,within_arc,moving = inputs
        return moving and {"both":within_arc and feet==2,"anywhere":feet in (1,2),
                           "bounded":within_arc and feet in (1,2)}[op]
    if field=="lane":
        outward,reverse,legal = inputs
        return {"both":outward and reverse and legal,"first":outward and legal,"any":outward or reverse}[op]
    if field=="sprint":
        feet = inputs[0]
        return feet>={"fraction":70.5,"fullcourt":94.,"surveyed":75.}[op]
    if field=="light":
        lit,first,opposite,center = inputs
        return {"either":opposite and center,"ordered":first==lit and opposite and center,"first":first==lit}[op]
    if field=="trials":
        return {"best":min,"average":lambda rows:sum(rows)/len(rows),"last":lambda rows:rows[-1]}[op](inputs)
    raise ValueError(field)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint",type=Path)
    source.add_argument("--audit",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result = (predict(a.checkpoint,CLAUSES,"NBA Draft Combine") if a.checkpoint else
              audit(json.loads(a.audit.read_text()),CLAUSES,HOLDOUT,execute))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
