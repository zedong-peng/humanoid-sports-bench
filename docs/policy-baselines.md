# Frozen G1 policies in the strength gym

The default G1 EDU now drives both Unitree Dex3-1 hands. GR00T N1.7 reads seven native finger encoders per hand and outputs seven named position targets. VIRAL selects the named `pos_0` or `pos_1` vector for each hand from its released checkpoint configuration. π0.5 supplies one ALOHA aperture per side. Its adapter maps that scalar to the Arena open/closed finger posture and projects the measured finger angles back to aperture for the next observation. The field adapters keep the weights frozen and restrict inference to the instruction and factory sensor packet. [GR00T mapping](../tools/evaluate_groot.py) · [VIRAL finger primitive](https://github.com/NVlabs/GR00T-VisualSim2Real/blob/92bf0863d4a9b6ee29849736152b7769bd45c49c/gr00t/rl/envs/base_task/finger_primitive_base.py) · [π0.5 mapping](../tools/evaluate_nfl.py)

GR00T N1.7 completed 0/2 native-hand pickup and return trials. It fell on approach to the left slot at 43.34 s and to the right slot at 92.70 s. The closest respective horizontal pelvis-to-target distances were 4.595 m and 5.233 m. Independent replay reproduced all 6,802 motor steps and both terminal states. [Dex3-1 entrance results and hardware inputs](dex3-results.md#strength-and-equipment-return-appendix) · [Both original entrance episodes](../notes/2026-12-02-dex3/pickup/groot17.json)

## Appendix · G1 with project twin-slide grippers

The primary strength scorecard reports kilograms per exercise. GR00T N1.7 has five recorded station attempts. The table below reports a separate equipment-handling task, `EmbodiedGym-PickupReturn-v0`. The 2.5 kg dumbbells in the left and right slots start 7.26 and 7.42 m from the pelvis in the horizontal plane. The referee requires two jaws around the chosen handle, a lift of at least 10 cm supported for one second, then weight transfer to the original shelf slot, release and 0.5 s of settling. These December 1, 2026 runs used the registered MuJoCo task, its 50 Hz motor interface, normal dynamic contacts, the entrance keyframe and its default 180 s limit. Each recorded episode had one reset. The policies received no gym demonstrations or training updates. [Strength scorecard](strength-scorecard.md) · [Pickup referee](../sports_bench/gym/pickup.py)

| Controller and inputs | Left target | Right target | Closest horizontal pelvis-to-target distance, left / right |
| --- | --- | --- | --- |
| VIRAL RGB student + HOMIE walk/stand, head camera and proprioception | Timeout at 180 s | Timeout at 180 s | 5.98 / 6.50 m |
| Lucky Robots, published joint-angle targets, scripted navigation with true poses | Fall at 1.62 s | Fall at 1.62 s | 7.18 / 7.32 m |
| Lucky Robots, same navigation with 50 Hz motor-gain compensation | Timeout at 180 s | Timeout at 180 s | 7.21 / 7.36 m |
| GR00T N1.7 G1 Factory + Arena HOMIE, language, head camera and proprioception, A100 | Fall at 150.52 s | Fall at 100.24 s | 4.33 / 5.34 m |

VIRAL moved the G1 a net 2.47 m in the left-target trial and 1.96 m in the right-target trial. The lower-body controller selected walking on 6,788 and 6,673 of the 9,000 control steps. All eight tabled episodes ended during approach. The jaws never contacted the chosen weight and peak target lift was 0 m. [GR00T entrance trajectories](../notes/2026-12-01-pickup-groot17.json)

At reset the target centres project to horizontal pixel coordinates −45 (left slot) and −35 (right slot) in the 160-pixel-wide head view. Searching for the rack requires a change in viewpoint. The slot changes the referee's goal. VIRAL is a fixed visuomotor policy with no language or slot input. The room and initial robot pose are deterministic, so the two slots do not constitute independent draws from a population of gyms. Distances and target contacts in the table are evaluator measurements. First-side and second-side trials each start from the entrance. [VIRAL episodes](../notes/2026-12-01-pickup-viral.json) · [Lucky Robots episodes](../notes/2026-12-01-pickup-lucky.json) · [Gain-compensated episodes](../notes/2026-12-01-pickup-lucky-gains.json)

## What controlled the motors

**VIRAL.** The authors released an RGB policy trained on a G1 tabletop manipulation sequence. We ran the ONNX student at step 023000 with the matching configuration and both frozen HOMIE lower-body networks. The adapter centre-crops the 160 × 120 head camera to 160 × 90, resizes it to 192 × 108, normalizes RGB per the checkpoint and supplies the training buffer's three-step camera delay. The 113 actor values use the authors' observation order, velocity scaling and action history. The adapter integrates eleven student outputs into velocity, right-arm and hand commands. HOMIE selects a gait from command speed and consumes six frames of proprioception. Joint names map all 29 body angles onto the gym robot. The two discrete finger primitives drive the two parallel jaws on each wrist. The original camera, hands, scenery and joint impedance differ from the gym. The adapter uses the student's own predictions throughout the episode. [VIRAL paper](https://arxiv.org/abs/2511.15200) · [Released controller and configuration](https://github.com/NVlabs/GR00T-VisualSim2Real/tree/92bf0863d4a9b6ee29849736152b7769bd45c49c) · [Local adapter](../tools/pickup_policies.py)

**Lucky Robots.** The authors provide a 99-input walker and a 36-input right-arm reacher operated with keyboard commands in their table scene. For this assisted test a waypoint driver supplied body-frame walking and turning commands using the true robot pose, target slot and measured base velocity. The grasp driver has access to the right palm, target pose and release phase. The walker must reach the rack before the driver activates the arm. In all four entrance trials it reached zero waypoints and the reacher received zero calls. The assisted result measures locomotion under the specified controller and driver. [Original challenge and checkpoints](https://github.com/luckyrobots/g1-manipulation-challenge/tree/0e9d1f9b61772905c9f7997b527f221dc7800fc9)

The author's hip-pitch actuator uses 40.179 N·m/rad. The gym uses 241.075 N·m/rad. The second Lucky run computed a position target that matches the source proportional and damping torque at the start of each 20 ms control interval. The gym's ordinary position servo and effort and joint limits remained active within the interval. Both gain-compensated episodes stayed upright until timeout. Final horizontal displacement from the entrance was 7.78 cm. [Gain-compensated run](../notes/2026-12-01-pickup-lucky-gains.json)

**Adapter controls.** On 16 seeded random six-frame histories per HOMIE network, the maximum absolute difference from the authors' PyTorch inference was zero across all 15 outputs. In the Lucky Robots authors' own scene, their unmodified walker responded to a −0.25 m/s command by moving 0.549 m backward in 3 s. Its pelvis stayed above 0.753 m. These checks exercise the published low-level policies. [Control results](../notes/2026-12-01-policy-port-check.json) · [Control procedure](../tools/check_policy_ports.py)

## Reproduction on CPU

From the project root, the following commands verify and cache pinned public files under `runs/` and evaluate the two target slots. Drop `--fetch` to use the cache offline. The large model files and CPU inference packages are optional. The simulation is stepped per action and the referee's time is simulation time. VIRAL's median wall time for the policy and adapter alone was about 25 ms per control step on the test CPU, above the 20 ms control interval. Each record includes the scene, referee, adapter and model digests and the numerical package versions. The archived VIRAL runner and adapter correspond to commit `65af5bf`. The scene and physics settings in these experiments are from v0.5.0.

```sh
uv run --frozen --with 'torch==2.2.2' --with 'numpy==1.26.4' --with 'onnxruntime==1.19.2' --with 'pillow==11.3.0' --with 'pyyaml>=6,<7' python -m tools.evaluate_pickup --policy viral --fetch --output runs/viral-result.json
uv run --frozen --with 'onnxruntime==1.19.2' python -m tools.evaluate_pickup --policy lucky --fetch --output runs/lucky-result.json
uv run --frozen --with 'onnxruntime==1.19.2' python -m tools.evaluate_pickup --policy lucky --match-lucky-gains --output runs/lucky-gains.json
```

For upstream parity checks, check out the two revisions recorded in the JSON control result. Provide the VIRAL source directory, its downloaded weights and the Lucky Robots checkout to `python -m tools.check_policy_ports --viral-source <source> --viral-weights runs/viral --lucky-source <source>` with the VIRAL Python dependencies above.

## GR00T N1.7 on the G1

The G1 Factory checkpoint was trained on nine simulated mobile manipulation tasks. Its release takes text, one head RGB image and 31 joint values. We supplied the instruction to walk to the rack, lift the designated 2.5 kg dumbbell by 10 cm, hold it for a second and return it to its original slot. Only the word “left” or “right” changed between episodes. The goal and robot pose in world coordinates were available exclusively to the scorer. [NVIDIA checkpoint](https://huggingface.co/nvidia/G1-Factory-GR00T-1.7/tree/e0f5a056257fc89b386b7584cd5978285c6a02de) · [Original evaluation configuration](https://github.com/NVlabs/G1-Factory/blob/81cf7909b13fe1a961aae9a4e457a5e786e4df8c/g1_factory/configs/gr00t/policy/LMBoxTableToShelfPnP_closedloop_config.yaml)

At each query the evaluator renders the normal G1 head camera at native 640 × 480. The frozen NVIDIA processor receives the lossless RGB pixels, instruction and current upper-body state. The four-step diffusion head predicts 40 actions. They are executed at 50 Hz before the camera is queried again. The same scene, physics, motor limits and referee apply to every episode. The Arena HOMIE controller handles the legs and waist using the predicted navigation and height commands and measured robot state. Arena sets the separate torso orientation command to zero. The two arms follow the seven predicted joint targets per side. The 35-channel VLA output also contains three waist targets. In the factory's HOMIE dispatch those targets are superseded by the balance controller. [Isaac-GR00T policy implementation](https://github.com/NVIDIA/Isaac-GR00T/blob/9c7e746b2cd37a810070a98ef41d290a07e806c2/gr00t/policy/gr00t_policy.py) · [Original Arena dispatcher](https://github.com/isaac-sim/IsaacLab-Arena/blob/c5826c87aa181442328c2c74c49f9e551b5c3d8c/isaaclab_arena_g1/g1_env/mdp/actions/g1_decoupled_wbc_joint_action.py) · [Gym adapter](../tools/evaluate_groot.py)

Each gym wrist has two parallel jaws. We project the seven predicted finger angles onto Arena's side-specific open-to-closed hand posture and map that fraction to the 24 mm travel of each jaw. The reverse map encodes the measured jaw opening for the next observation. This translation loses independent finger motion. In two independent three-second controls, each of the 15 lower-body targets matched Arena's original HOMIE implementation at all 150 steps per control. With a 0.35 m/s forward command the robot advanced 0.151 m along the aisle. With a zero command it moved 0.034 m backwards. It remained upright in both tests. [Controller check](../notes/2026-12-01-groot17-bridge.json) · [Control procedure](../tools/check_groot_bridge.py)

### Reproduce the GR00T evaluation

The worker uses Python 3.12, NVIDIA's G1 Factory release and the Isaac-GR00T source revision pinned by the factory. All retained backbone tensors are present in the factory checkpoint. Eight public configuration files from Qwen have identical Git blob IDs to the corresponding architecture, tokenizer and image processor files listed by Cosmos-Reason2-2B. The worker initializes that architecture, loads the factory shards, checks the publisher's manifest and compares every state tensor to its checkpoint value at the inference precision. Both backends use PyTorch scaled dot-product attention and bfloat16. The main results used an NVIDIA A100 40 GB, CUDA 12.8 and PyTorch 2.9.0. All 1,031 retained tensors matched the published checkpoint at inference precision. [Factory file manifest](https://huggingface.co/nvidia/G1-Factory-GR00T-1.7/blob/e0f5a056257fc89b386b7584cd5978285c6a02de/SHA256SUMS) · [Qwen files](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) · [Cosmos file listing](https://huggingface.co/nvidia/Cosmos-Reason2-2B/tree/9ce19a195e423419c349abfc86fd07178b230561) · [Worker](../tools/groot_worker.py)

From the project root, prepare the optional Linux inference environment and download the assets. All model files live under the ignored `runs/` directory.

```sh
mkdir -p runs/groot17/wbc
git clone https://github.com/NVIDIA/Isaac-GR00T runs/isaac-groot
git -C runs/isaac-groot checkout 9c7e746b2cd37a810070a98ef41d290a07e806c2
uv venv --python 3.12 runs/groot17/env
uv pip install --python runs/groot17/env/bin/python --torch-backend cu128 'torch==2.9.0' 'torchvision==0.24.0'
uv pip install --python runs/groot17/env/bin/python -r tools/groot-worker-requirements.txt
runs/groot17/env/bin/hf download nvidia/G1-Factory-GR00T-1.7 --revision e0f5a056257fc89b386b7584cd5978285c6a02de --include 'model-*.safetensors' model.safetensors.index.json config.json embodiment_id.json processor_config.json statistics.json SHA256SUMS --local-dir runs/groot17/checkpoint
runs/groot17/env/bin/hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --include config.json chat_template.json merges.txt tokenizer.json tokenizer_config.json preprocessor_config.json video_preprocessor_config.json vocab.json --local-dir runs/groot17/qwen-config
for mode in stand walk; do
  curl -fL "https://omniverse-content-staging.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Arena/wbc_policy/models/homie_v2/$mode.onnx" -o "runs/groot17/wbc/$mode.onnx"
done
```

The evaluator can launch its worker locally as below, or over a private SSH pipe. Only a head image, proprioception and the instruction go to a remote worker. The solver advances exclusively through registered environment steps.

```sh
PYTHONPATH=runs/isaac-groot HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
  uv run --frozen --with 'onnxruntime==1.19.2' --with 'pillow==11.3.0' \
  python -m tools.evaluate_groot --output runs/groot17/result.json \
  --worker runs/groot17/env/bin/python tools/groot_worker.py \
  --checkpoint runs/groot17/checkpoint --qwen-config runs/groot17/qwen-config --device cuda:0 --threads 4
```

For the five station starts, use the same worker command and change the evaluator to `python -m tools.evaluate_strength --record-all --output runs/groot17/stations.json`. For CPU inference, install the CPU wheels using `--torch-backend cpu` and pass `--device cpu --threads 8` to the worker. A separate CPU left-target trial ended in a fall at 73.42 s with closest approach 5.27 m and zero jaw contact. Backend-specific noise generation and numerical execution affect the path. The repeated seed and layout provide a backend comparison. [CPU trial](../notes/2026-12-01-pickup-groot17-cpu.json) · [Station instructions and results](strength-scorecard.md)

## Other current candidates

NVIDIA publishes a GR00T N1.6 checkpoint fine-tuned for a G1 that transfers a box from a shelf to a bin in Isaac Lab Arena. Its documented deployment combines a vision-language-action policy and whole-body control on Linux with NVIDIA hardware. Zero-HLM reports an October 2026 result using GR00T N1.7 fine-tuned on simulated demonstrations for three G1 tasks. The G1 Factory evaluation above used a different checkpoint. Gym episodes for the N1.6 box and Zero-HLM checkpoints remain open. [N1.6 checkpoint and supported hardware](https://huggingface.co/nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation) · [NVIDIA whole-body control workflow](https://developer.nvidia.com/blog/building-generalist-humanoid-capabilities-with-nvidia-isaac-gr00t-n1-6-using-a-sim-to-real-workflow/) · [Zero-HLM paper](https://arxiv.org/abs/2610.35075)

## OpenPI π0.5 upper-body reference

Use the released `pi05_base` checkpoint, its Trossen normalization statistics, the publisher's `pi05_aloha` transforms and the existing NVIDIA Arena HOMIE standing controller. The reference uses one frozen configuration for both the NFL entrance and the original left-slot 2.5 kg pickup. The lower body receives a constant zero navigation command and a 0.74 m height command. HOMIE generates the twelve leg and three waist targets using joint positions, velocities, pelvis gyro and onboard gravity estimate. This adapter measures what the coupled system can do from the entrance. A failed approach leaves at-station manipulation unobserved. [Pinned openpi source](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [NVIDIA lower-body adapter](../tools/evaluate_groot.py)

The upper body reads the command, a factory head RGB frame and 14 encoder-derived values. The head substitutes for the ALOHA base camera. The publisher's input transform masks its two missing wrist views. Its six arm channels map in order to G1 shoulder yaw, shoulder pitch, elbow, wrist roll, wrist pitch and wrist yaw on each side. The remaining shoulder-roll motor follows its current encoder position. In the archived twin-slide scene, the gripper channel mapped normalized opening to the jaws' 0–24 mm travel. With the two Dex3-1 hands, each scalar opening interpolates between an open hand and the same fixed seven-joint closure used by the frozen field adapter. The mapping uses joint angles directly across the two robots, with G1 joint-limit clipping. The worker applies the released quantile normalization and delta-to-absolute transforms, samples 50 actions per call (seed 0, default ten flow steps) and executes the chunk at 50 Hz. This reference uses factory RGB, encoders and pelvis IMU. Depth and LiDAR are available to other adapters. [Frozen model worker](../tools/pi05_worker.py) · [Mapping and input boundary](../tools/evaluate_nfl.py) · [Pickup evaluator and replay](../tools/evaluate_pi05_pickup.py)

| Frozen upper-body reference | Task | Completed | Last phase | Closest hand geometry center to handle | Qualifying grip |
| --- | --- | --- | --- | ---: | ---: |
| π0.5 base + HOMIE stand, archived twin-slide hands | Left 2.5 kg dumbbell, entrance to return | 0/1 | Approach timed out at 30.0 s | 6.940 m | 0 steps |
| π0.5 base + HOMIE stand, native Dex3-1 hands | Left 2.5 kg dumbbell, entrance to return | 0/1 | Approach timed out at 30.0 s | 6.947 m | 0 steps |

The pelvis moved 4.39 cm with the twin slides and 5.19 cm with the native fingers. The worker produced 30 distinct action chunks across 1,500 motor intervals in each trial. The native run took 50.4 minutes on CPU. Both trials ended during approach, leaving at-rack grasp and equipment return unobserved. [Twin-slide episode](../notes/2026-12-02-nfl/pi05-pickup.json) · [Native episode, RGB and action digests](../notes/2026-12-02-dex3/pickup/pi05.json) · [Native motor tape](../notes/2026-12-02-dex3/pickup/pi05-e0ecc5af9658.npz)

In the marked NFL venue the same frozen model ran from one instruction for 30.0 s, produced 30 distinct 50-action chunks, and reached 0/6 stations. Its pelvis moved at most 5.50 cm from the entrance and came within 3.165 m of the vertical station center. The suite composite is unavailable. The CPU wall time was 57.9 minutes. Both this run and the pickup experiment used seed zero and identical weights and joint mapping. The standing lower body received a fixed zero navigation command in both trials. [NFL episode](../notes/2026-12-02-nfl/pi05.json) · [Comparison table](nfl-combine.md#entrance-runs)

CPU reproduction uses openpi commit `215abfb217dbac7d5f1273282331b9b1866c0479`, Python 3.11.18, JAX/JAXlib 0.5.3, Flax 0.10.2, Orbax 0.11.13, NumPy 1.26.4, CPU PyTorch 2.7.1, and Transformers 4.53.2 in a separate worker environment. The simulator keeps its frozen environment. In `runs/pi05/`, place the source checkout in `source`, the worker environment in `env`, the publisher manifest below in `publisher-generations.json`, and the listed objects under `checkpoint` preserving the path after `checkpoints/pi05_base/`. Each object is publicly downloadable at `https://storage.googleapis.com/openpi-assets/<name>?generation=<generation>`. Verify size and the published MD5, or CRC32C for composite objects. The publisher's PaliGemma tokenizer has SHA-256 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`. Provide the verified Arena stand/walk ONNX pair at `runs/groot17/wbc/`. The recorded CPU runs use the software Mesa renderer and hide CUDA. [Immutable public checkpoint manifest](../notes/2026-12-02-nfl/pi05-weights.json) · [Tokenizer path in upstream code](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py)

```sh
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 30,31 .venv/bin/python -m tools.evaluate_nfl --policy pi05 --output runs/pi05/nfl-result.json
taskset -c 30,31 .venv/bin/python -m tools.evaluate_pi05_pickup --record-motors --output runs/pi05/pickup-result.json
taskset -c 30,31 .venv/bin/python -m tools.evaluate_pi05_pickup --verify runs/pi05/pickup-result.json
```
