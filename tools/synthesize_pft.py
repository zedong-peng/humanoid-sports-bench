"""Compile Marine fitness protocol clauses into a bounded executable event description."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT/"standards/originals/usmc-pft-ch5-pages-25-48.pdf"
DEST = ROOT/"standards/synthesis"
MODEL_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"

# Each option is an executable value with a natural-language rendering. The model
# sees the issuing text and choices and never receives labelled evaluation traces.
SLOTS = {
    "pullup.sequence": (3, "When is one valid repetition completed?",
        [(["dead_hang","chin_above"], "when the chin first rises above the bar"),
         (["dead_hang","chin_above","dead_hang"], "after raising the chin above the bar and lowering back to full arm extension"),
         (["dead_hang","halfway","dead_hang"], "after any partial lift and return to the hang")]),
    "pullup.reject": (3, "Which action invalidates a repetition?",
        [("kipping","whipping or kipping to help the ascent"),("bent_knees","any knee bend"),
         ("overhand","using an overhand grip")]),
    "pushup.sequence": (4, "What constitutes one correct complete push-up?",
        [(["extended","parallel"],"lower to the required depth only"),
         (["extended","shallow","extended"],"lower part way and return"),
         (["extended","parallel","extended"],"lower until the upper arms are at least parallel and return to full extension")]),
    "pushup.retest": (4, "What happens when a repetition among the first ten is performed incorrectly?",
        [("repeat_number","ignore the error and continue the same set"),
         ("retest","send the participant to the end of the line for a retest"),("end_session","end the full physical fitness test")]),
    "plank.stop": (6, "Which listed occurrence directly terminates a plank?",
        [("hand_lifted","either hand leaves the floor"),("trembling","trembling while maintaining proper position"),
         ("fist","the athlete uses closed fists")]),
    "plank.maximum_s": (15, "According to the scoring table, at what time are 100 points earned?",
        [(250,"4 minutes 10 seconds"),(225,"3 minutes 45 seconds"),(210,"3 minutes 30 seconds")]),
    "run3mi.sequence": (7, "On the surveyed out-and-back version of this course, what must the participant traverse?",
        [(["start","finish"],"pass the start and finish without reaching the turnaround"),
         (["start","turn","finish"],"run from the start to the marked turnaround and back to the finish"),
         (["start","turn"],"reach the turnaround once")]),
    "session.upper": (2, "Two upper-body events are offered. How is the choice made for one official test?",
        [("sum","add both tests"),("maximum","perform both and take their larger result"),
         ("predeclared","declare one event before the test and score that event")]),
}


def prompts():
    result = {}
    for field,(page,question,options) in SLOTS.items():
        clause = subprocess.check_output(["pdftotext","-layout","-f",str(page),"-l",str(page),
                                          str(PDF),"-"],text=True).strip()
        choices = "\n".join(f"{chr(65+i)}. {label}" for i,(_,label) in enumerate(options))
        prompt = ("Use the quoted Marine fitness order to select the one instruction supported by the page. "
                  "Reply with one letter A, B or C.\n\n"+clause+"\n\n"+question+"\n"+choices)
        result[field] = {"prompt":prompt,"full_order_pdf_page":page+24}
    return result


def predict(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with (checkpoint/"model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != MODEL_SHA:
            raise ValueError("The checkpoint differs from the published model revision")
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,dtype=torch.float32).eval()
    letters = [tok.encode(letter,add_special_tokens=False) for letter in "ABC"]
    if any(len(ids)!=1 for ids in letters):
        raise ValueError("This grammar requires single-token answer letters")
    choices = [ids[0] for ids in letters]
    fields={}
    for field,record in prompts().items():
        message = [{"role":"user","content":record["prompt"]}]
        msg = tok.apply_chat_template(message,add_generation_prompt=True,tokenize=False)
        ids = tok(msg,return_tensors="pt")
        with torch.inference_mode():
            logits = model(**ids).logits[0,-1,choices].float()
        index=int(logits.argmax())
        fields[field]={"letter":"ABC"[index],"value":SLOTS[field][2][index][0],
                       "logits_ABC":[round(float(x),6) for x in logits],
                       "prompt_sha256":hashlib.sha256(record["prompt"].encode()).hexdigest(),
                       "full_order_pdf_page":record["full_order_pdf_page"]}
    return {"model":"Qwen/Qwen2.5-0.5B-Instruct","revision":MODEL_REV,"weights_sha256":MODEL_SHA,
            "device":"cpu","torch":torch.__version__,"decoding":"single-token constrained argmax",
            "pdf_sha256":hashlib.sha256(PDF.read_bytes()).hexdigest(),"fields":fields}


def execute(program,case):
    """Interpret only typed operations over labelled movement primitives and seconds."""
    field = case["field"]
    value = program["fields"][field]["value"]
    if value not in [candidate for candidate,_ in SLOTS[field][2]]:
        raise ValueError(f"Unknown operation for {field}")
    inputs = case["input"]
    if field.endswith(".sequence"):
        stage = 0
        for item in inputs:
            if item == value[stage]:
                stage += 1
            if stage == len(value):
                return True
        return False
    if field == "plank.maximum_s":
        return min(inputs,value)
    if field in ("pullup.reject","plank.stop"):
        return value in inputs
    if field == "session.upper":
        if value == "predeclared":
            return inputs[inputs["declared"]]
        pts=[inputs["pullup"],inputs["pushup"]]
        return max(pts) if value=="maximum" else sum(pts)
    return value if inputs < 10 else "repeat_number"


def audit(program):
    cases=json.loads((DEST/"pft-holdout.json").read_text())
    results=[]
    for case in cases:
        actual=execute(program,case)
        results.append({"id":case["id"],"field":case["field"],"expected":case["expected"],
                        "actual":actual,"match":type(actual)==type(case["expected"]) and actual==case["expected"]})
    failures=[r for r in results if not r["match"]]
    return {"cases":len(results),"correct":len(results)-len(failures),"accepted":not failures,
            "false_accepts":sum(r["actual"] is True and r["expected"] is False for r in failures),
            "false_rejects":sum(r["actual"] is False and r["expected"] is True for r in failures),
            "program_sha256":hashlib.sha256(json.dumps(program,sort_keys=True).encode()).hexdigest(),
            "holdout_sha256":hashlib.sha256((DEST/"pft-holdout.json").read_bytes()).hexdigest(),
            "results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint",type=Path)
    mode.add_argument("--audit",type=Path)
    mode.add_argument("--prompts",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.checkpoint:
        result=predict(args.checkpoint)
    elif args.audit:
        result=audit(json.loads(args.audit.read_bytes()))
    else:
        result=prompts()
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
