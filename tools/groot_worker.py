"""Run NVIDIA's G1 Factory N1.7 policy on a local machine or across an SSH pipe."""

import argparse
import base64
import contextlib
import hashlib
import io
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

CHECKPOINT_REV = "e0f5a056257fc89b386b7584cd5978285c6a02de"
SOURCE_REV = "9c7e746b2cd37a810070a98ef41d290a07e806c2"
QWEN_REV = "89644892e4d85e24eaac8bacfd4f463576704203"
# These eight public Qwen files have the same Git blobs in Cosmos-Reason2-2B.
MANIFEST_SHA256 = "1d5083f159bb5a105807149fe07609d289f29cba3dbcb15783e7ec8805c9a20f"
QWEN_BLOBS = {
    "config.json": "0cd8c646eb55794594b14fefcd1d3acea5cc000f",
    "chat_template.json": "e49e75bdda104c8de941eb20e0b3765184fb27bc",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "preprocessor_config.json": "2ea84a437d448ff71b08df68fdd949d5cc4ebb64",
    "tokenizer.json": "c6cc1014128b19d1fc46b1d30a23e3b1d35db421",
    "tokenizer_config.json": "d3d3763207692c78780f4bf42d4dadf49a5c8012",
    "video_preprocessor_config.json": "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}


def load(checkpoint, qwen, device):
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from safetensors import safe_open
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    digests = {}
    master = (checkpoint / "SHA256SUMS").read_bytes()
    if hashlib.sha256(master).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected G1 Factory checksum manifest")
    for line in master.decode().splitlines():
        digest, name = line.split()
        if name in {
            "config.json",
            "embodiment_id.json",
            "processor_config.json",
            "statistics.json",
            "model.safetensors.index.json",
        } or name.endswith(".safetensors"):
            with (checkpoint / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checkpoint checksum mismatch for {name}")
            digests[name] = digest
    for name, digest in QWEN_BLOBS.items():
        data = (qwen / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != digest:
            raise ValueError(f"Processor blob mismatch for {name}")

    # The G1 release includes the entire retained Cosmos backbone. Construct its
    # architecture, then let the outer pretrained loader populate every tensor.
    cfg = Qwen3VLConfig.from_pretrained(qwen, local_files_only=True)

    def construct(_name, **kwargs):
        cfg._attn_implementation = kwargs.get("attn_implementation", "sdpa")
        return Qwen3VLForConditionalGeneration(cfg)

    original_processor = processing.build_processor

    def processor(_name, kwargs):
        return original_processor(str(qwen), {**kwargs, "local_files_only": True})

    with (
        patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", construct),
        patch.object(processing, "build_processor", processor),
    ):
        policy = Gr00tPolicy("NEW_EMBODIMENT", str(checkpoint), device=device)

    tensors = policy.model.state_dict()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    if set(tensors) != set(index):
        raise ValueError(
            f"Model/checkpoint key mismatch: {sorted(set(tensors) ^ set(index))}"
        )
    # Check tied embeddings, dtype conversion and every retained parameter against disk.
    for shard in sorted(set(index.values())):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as source:
            for name in sorted(source.keys()):
                value = tensors[name]
                if not torch.equal(
                    value.cpu(), source.get_tensor(name).to(value.dtype)
                ):
                    raise ValueError(f"Loaded tensor differs from checkpoint: {name}")
    return policy, {
        "model": "nvidia/G1-Factory-GR00T-1.7",
        "checkpoint_revision": CHECKPOINT_REV,
        "isaac_groot_revision": SOURCE_REV,
        "qwen_config_revision": QWEN_REV,
        "verified_state_tensors": len(tensors),
        "checkpoint_sha256": digests,
        "qwen_config_git_blobs": QWEN_BLOBS,
        "device": device,
        "dtype": str(policy.model.dtype),
        "torch_threads": torch.get_num_threads(),
        "worker_python": platform.python_version(),
        "accelerator": torch.cuda.get_device_name(device)
        if torch.device(device).type == "cuda"
        else "CPU",
        "cuda_runtime": torch.version.cuda,
        "backbone_attention": cfg._attn_implementation,
        "language_key": policy.language_key,
        "versions": {
            n: version(n)
            for n in (
                "torch",
                "torchvision",
                "transformers",
                "diffusers",
                "numpy",
                "pillow",
                "albumentations",
                "safetensors",
            )
        },
        "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=8, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        policy, report = load(args.checkpoint, args.qwen_config, args.device)
        print(json.dumps(report, allow_nan=False), file=out, flush=True)
        for line in sys.stdin:
            packet = json.loads(line)
            if "seed" in packet:
                torch.manual_seed(packet["seed"])
            rgb = np.asarray(
                Image.open(io.BytesIO(base64.b64decode(packet["png"], validate=True)))
            )
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError("Expected native 640 x 480 RGB")
            observation = {
                "video": {"ego_view": rgb[None, None]},
                "state": {
                    k: np.asarray(v, np.float32)[None, None]
                    for k, v in packet["state"].items()
                },
                "language": {policy.language_key: [[packet["instruction"]]]},
            }
            start = time.monotonic()
            actions, _ = policy.get_action(observation)
            response = {
                "action": {k: v[0].tolist() for k, v in actions.items()},
                "inference_wall_s": time.monotonic() - start,
            }
            print(json.dumps(response, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
