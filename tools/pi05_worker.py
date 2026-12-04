"""CPU JSON-lines worker for the published openpi pi05_base with its Trossen transforms."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models import model, pi0_config, tokenizer
from openpi.policies import aloha_policy, policy
from openpi.shared import normalize

REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"


def load_policy(folder):
    config = pi0_config.Pi0Config(pi05=True)
    net = config.load(model.restore_params(folder / "params", dtype=jnp.bfloat16))
    stats = normalize.load(folder / "assets/trossen")
    mask = transforms.make_bool_mask(6, -1, 6, -1)
    chain = [aloha_policy.AlohaInputs(), transforms.DeltaActions(mask),
             transforms.Normalize(stats, use_quantiles=True), transforms.ResizeImages(224, 224),
             transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(config.max_token_len),
                                       discrete_state_input=config.discrete_state_input),
             transforms.PadStatesAndActions(config.action_dim)]
    output = [transforms.Unnormalize(stats, use_quantiles=True),
              transforms.AbsoluteActions(mask), aloha_policy.AlohaOutputs()]
    return policy.Policy(net, transforms=chain, output_transforms=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise ValueError("This reference run was budgeted for CPU")
    controller = load_policy(args.folder)
    print(json.dumps({"model": "pi05_base", "config": "pi05_aloha", "source": REVISION,
                      "jax": jax.__version__, "backend": jax.default_backend(),
                      "weights_manifest_sha256": hashlib.sha256(
                          (args.folder.parent/"publisher-generations.json").read_bytes()).hexdigest()}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(request["png"]))).convert("RGB"))
        state = np.asarray(request["state"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected two six-joint arm states and two openings")
        result = controller.infer({"images": {"cam_high": image.transpose(2, 0, 1)},
                                   "state": state, "prompt": request["instruction"]})
        actions = np.asarray(result["actions"], np.float32)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Unexpected pi05_aloha action chunk")
        print(json.dumps({"actions": actions.tolist(), "sha256": hashlib.sha256(actions.tobytes()).hexdigest()}),
              flush=True)


if __name__ == "__main__":
    main()
