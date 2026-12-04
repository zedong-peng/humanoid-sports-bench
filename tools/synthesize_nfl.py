"""Select six bounded referee operations from public Combine text and audit on unseen examples."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from tools.synthesize_pft import MODEL_REV, MODEL_SHA

ROOT = Path(__file__).resolve().parents[1]
CLAUSES = ROOT / "standards/synthesis/nfl-clauses.json"
HOLDOUT = ROOT / "standards/synthesis/nfl-holdout.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predict(checkpoint, clauses_path=CLAUSES, test_name="NFL Combine"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if sha(checkpoint / "model.safetensors") != MODEL_SHA:
        raise ValueError("Unexpected Qwen weights")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                torch_dtype=torch.float32).to("cpu").eval()
    alternatives = [tokenizer.encode(x, add_special_tokens=False) for x in "ABC"]
    if any(len(ids) != 1 for ids in alternatives):
        raise ValueError("Answer letters must be individual tokens")
    choices = [ids[0] for ids in alternatives]
    fields = {}
    for field, clause in json.loads(clauses_path.read_bytes()).items():
        labels = [letter + ". " + option[1] for letter, option in zip("ABC", clause["choices"])]
        prompt = "\n".join([f"Select the rule supported by this {test_name} excerpt. Reply A, B or C.",
                            clause["quote"], clause["question"], *labels])
        msg = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, tokenize=False)
        with torch.inference_mode():
            logits = model(**tokenizer(msg,return_tensors="pt")).logits[0,-1,choices].float()
        index = int(logits.argmax())
        fields[field] = {"operation": clause["choices"][index][0], "letter": "ABC"[index],
                         "logits_ABC": logits.tolist(), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    return {"model": "Qwen/Qwen2.5-0.5B-Instruct", "model_revision": MODEL_REV, "weights_sha256": MODEL_SHA,
            "torch": torch.__version__, "device": "cpu", "clauses_sha256": sha(clauses_path), "fields": fields}


def execute(field, operation, inputs):
    if field == "vertical":
        standing, touched = inputs
        return {"touched": touched, "difference": touched-standing, "standing": standing}[operation]
    if field == "broad_jump":
        landed, stepped = inputs
        return landed and {"either": True, "step": stepped, "still": not stepped}[operation]
    if field == "forty":
        times = [t for t in inputs if t is not None]
        return {"best": min, "mean": mean, "last": lambda a: a[-1]}[operation](times) if times else None
    if field == "cone":
        rounded, far_weave, return_round = inputs
        return {"near": rounded, "touch": far_weave, "weave": rounded and far_weave and return_round}[operation]
    if field == "shuttle":
        first, second, finish = inputs
        return {"all": first and second and finish, "turns": first and second, "one": first or second}[operation]
    if field == "bench":
        load, body, count = inputs
        eligible = {"fixed225": load == 225, "own": load == body, "any": True}[operation]
        return count if eligible else None
    raise ValueError(f"Unknown field {field}")


def audit(program, clauses_path=CLAUSES, holdout_path=HOLDOUT, interpreter=execute):
    clauses = json.loads(clauses_path.read_bytes())
    if program["clauses_sha256"] != sha(clauses_path):
        raise ValueError("The program was made from different clauses")
    results = []
    for case in json.loads(holdout_path.read_bytes()):
        field = case["field"]
        op = program["fields"][field]["operation"]
        if op not in [x[0] for x in clauses[field]["choices"]]:
            raise ValueError(f"Unknown operation {op} for {field}")
        expected = case["expected"]
        actual = interpreter(field,op,case["input"])
        match = actual == expected and isinstance(actual,bool) == isinstance(expected,bool)
        results.append(dict(id=case["id"], field=field, actual=actual, expected=expected, match=match))
    correct = sum(r["match"] for r in results)
    return {"scope":"Six encoded clauses over labelled measurements and movement primitives",
            "cases":len(results), "correct":correct, "accepted":correct==len(results),
            "holdout_sha256":sha(holdout_path), "results":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--audit", type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    result = predict(args.checkpoint) if args.checkpoint else audit(json.loads(args.audit.read_bytes()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
