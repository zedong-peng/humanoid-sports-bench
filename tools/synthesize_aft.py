"""Select an executable choice for each sourced Army clause and test the frozen choices."""
import argparse
import json
from pathlib import Path

from tools.synthesize_nfl import audit, predict

ROOT = Path(__file__).resolve().parents[1]
CLAUSES = ROOT / "standards/synthesis/aft-clauses.json"
HOLDOUT = ROOT / "standards/synthesis/aft-holdout.json"


def execute(field, op, data):
    if field=="mdl":
        reps,lb = data
        minimum = {"single":1,"triple":3,"double":2}[op]
        return lb if reps>=minimum else 0
    if field=="hrp":
        locked,t_position,returned = data
        return {"lock":locked,"arms":locked and t_position,
                "full":locked and t_position and returned}[op]
    if field=="sdc":
        far_edge,near_edge,grip = data
        return grip and {"partial":far_edge>=25.,"full":near_edge>=25.,"handle":True}[op]
    if field=="plk":
        shaking,raised_foot,contact_ok = data
        return {"shaking":not shaking,"supported":contact_ok and not raised_foot,
                "legs":not raised_foot}[op]
    if field=="run":
        walked,left,assisted,finish = data
        return finish and {"continuous":not walked and not left and not assisted,
                           "unaided":not left and not assisted,"record_any":True}[op]
    if field=="clock":
        prep,start,finish = data
        return {"finish":finish-prep<=7200,"race":finish-start<=7200,"start":start-prep<=7200}[op]
    raise ValueError(field)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--checkpoint",type=Path)
    choice.add_argument("--audit",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    report=(predict(args.checkpoint,CLAUSES,"Army Fitness Test") if args.checkpoint
            else audit(json.loads(args.audit.read_text()),CLAUSES,HOLDOUT,execute))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
