"""Apply the Marine appendix route-selection rule to completed session records."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from sports_bench.referees.pft import select_sessions, session_score


# d570312 moved the three-mile course into OutAndBack. The upper-body, plank
# and table code is identical. The affected legacy sessions stopped at preflight.
COURSE_REFACTOR = {
    "a3102364d120fc7f2e6368d8684834fd45492c6fa046e17091c3fdbf07b9848c",
    "1ce69e83e1051954fed163d9cec4755a4084c9a9051adeb34f9835a3de29ef42",
}


def paired_routes(directory, policy):
    probe_path = directory / f"run-{policy}.json"
    probe_bytes = probe_path.read_bytes()
    probe = json.loads(probe_bytes)
    if probe["policy"] != policy or probe["target_distance_m"] != 50:
        raise ValueError(f"Unexpected 50 m preflight in {probe_path}")
    probe_hash = sha256(probe_bytes).hexdigest()
    probe_files = probe.get("input_file_sha256", {})
    probe_weights = probe_files.get("worker", {}).get("checkpoint_sha256", probe_files.get("file_sha256", probe_files))
    routes = {}
    scores = {}
    identity = None
    for upper in ("pullup", "pushup"):
        path = directory / f"{policy}-{upper}.json"
        if not path.exists():
            routes[upper] = None
            continue
        content = path.read_bytes()
        record = json.loads(content)
        card = record["scorecard"]
        provenance = record["provenance"]
        details = record.get("policy_details", {})
        if (
            record["policy"] != policy or record["evaluation"] != "continuous_session"
            or record["reset_count"] != 1 or card["upper"] != upper or card["phase"] != "finished"
            or record["run_probe_sha256"] != probe_hash
            or provenance.get("hand_model") != probe.get("hand_model")
        ):
            raise ValueError(f"Route does not match the policy, preflight or completed session in {path}")
        if (record["policy_file_sha256"] != probe_weights
                or details.get("homie_sha256") != probe_files.get("homie_sha256")):
            raise ValueError(f"The preflight and session used different controller weights in {path}")
        current = {key: provenance[key] for key in (
            "seed", "scene_sha256", "starts_sha256", "observer_sha256",
            "mujoco", "numpy", "gymnasium",
        )}
        current.update(bar=card["bar"], policy_file_sha256=record["policy_file_sha256"])
        current.update({key: details.get(key) for key in (
            "pft_adapter_sha256", "original_adapter_sha256", "input", "revision",
        )})
        if identity is not None and current != identity:
            raise ValueError(f"The two {policy} routes use different hardware, policies or session settings")
        identity = current
        records = card["records"]
        raw = {
            event: records[event]["raw"] if event in records else None
            for event in (upper, "plank", "run3mi")
        }
        score = session_score(upper, raw[upper], raw["plank"], raw["run3mi"], sex="M", age=30)
        if any(card[key] != score[key] for key in score):
            raise ValueError(f"Original reported points disagree with the age-30 general table in {path}")
        scores[upper] = score
        routes[upper] = {
            "file": path.name, "sha256": sha256(content).hexdigest(), "raw": raw,
            "referee_sha256": provenance["referee_sha256"],
            "run_reason": records["run3mi"]["reason"] if "run3mi" in records else None,
            "points": {event: row["points"] for event, row in score["events"].items()},
            "total": score["total"], "classification": score["classification"],
        }
        if "setup_profile" in card:
            geometry = card["initial_geometry"]
            if not geometry["admitted"] or not 0 <= geometry["max_overlap_m"] <= geometry["tolerance_m"]:
                raise ValueError(f"The Marine session starts in an invalid contact state in {path}")
            routes[upper].update(setup_profile=card["setup_profile"], initial_geometry=geometry)
    selected = None
    if len(scores) == 2:
        revisions = {row["referee_sha256"] for row in routes.values()}
        if len(revisions) > 1 and not (
            revisions == COURSE_REFACTOR
            and all(row["run_reason"] == "no_qualifying_short_run" for row in routes.values())
        ):
            raise ValueError(f"The two {policy} routes use incompatible referee revisions")
        selected = select_sessions(scores["pullup"], scores["pushup"])
    return {
        "policy": policy, "hand_model": probe.get("hand_model"), "routes": routes,
        "preflight": {"file": probe_path.name, "sha256": probe_hash,
                      "best_upright_one_second_mps": probe["max_forward_mps_1s"]},
        "selected": {key: selected[key] for key in ("upper", "total", "classification", "normalized")}
                    if selected is not None else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {"profile": "general male, age 30, low altitude",
            "controllers": [paired_routes(args.directory, policy) for policy in ("pd", "viral", "lucky", "groot17")]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as temporary:
        temporary.write(content)
    Path(temporary.name).replace(args.output)
