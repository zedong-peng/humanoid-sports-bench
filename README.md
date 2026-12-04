# Humanoid Sports Bench

**A MuJoCo benchmark that tests a humanoid robot on three real human fitness tests: the NFL Scouting Combine, the US Army Fitness Test (AFT) and the NBA Draft Combine.** The robot gets one natural-language instruction at the venue entrance. From there it has to find each station, perform the events in official order and return. Hand-written referees score each event in its native units and compare it with real human score tables.

The default robot is a Unitree G1 EDU (29 body DoF) with two Dex3-1 hands (14 finger DoF), running on its stock factory sensors. **v1.0 result: none of the frozen public policies we tested completes any suite.**

<p align="center">
  <img src="docs/media/venues.gif" width="720" alt="The three main venues at reset: NFL Combine field, Army AFT lanes and NBA court, with the G1 standing at each entrance">
</p>

<table>
<tr>
<td width="50%"><img src="docs/media/nfl-groot-entrance.gif" alt="GR00T N1.7 walking from the NFL entrance past the first station to the bench press and standing there until the cutoff"></td>
<td width="50%"><img src="docs/media/aft-hrp-witness.gif" alt="Scripted station witness completing one Army hand-release push-up"></td>
</tr>
<tr>
<td valign="top"><b>Frozen policy from the entrance (real rerun, uncut).</b> The instruction says to start at the vertical-jump vanes. GR00T N1.7 + HOMIE instead walks to the 225 lb bench and stands there until the 30 s cutoff. The referee credits no station: 0 / 6 events. <a href="docs/media/nfl-groot-entrance.mp4">mp4</a> · <a href="notes/2026-12-05-groot17-nfl-rerun-record-sources.json">record</a></td>
<td valign="top"><b>Scripted station witness (not a policy).</b> Starting at the station, a scripted motor tape completes one legal Army hand-release push-up. The production referee credits 1 rep, which is worth 0 AFT points. Re-simulated from the archived tape. <a href="docs/media/aft-hrp-witness.mp4">mp4</a></td>
</tr>
</table>

## Results (v1.0)

All rows use G1 EDU + 2× Dex3-1 on MuJoCo 3.10.0, seed 0. **Station witnesses** are scripted motions that start at a station with world-state access. They only show that a station is physically reachable and earn no policy score. **Entrance baselines** are frozen public controllers that start at the entrance with only the instruction and the robot's stock sensors.

| Suite (Gymnasium ID) | Events and human reference | Station witnesses | Entrance baselines: GR00T N1.7, π0.5, Direct PD |
| --- | --- | --- | --- |
| **NFL Scouting Combine** `EmbodiedGym-NFLCombine-v0` | 40 yd, 225 lb bench, vertical, broad, 3-cone, shuttle. Compared with 2000–2026 combine players (8,504 player-years, excluding 2021). | 5 / 6 reachable, all at the 0th percentile. **225 lb bench: undetermined.** | **0 / 6.** In the archived run only GR00T reached a station (vertical, 9.62 s), then fell. Two later reruns did not reproduce the arrival (see [Notes](#notes)). π0.5 and PD withdrew at 30 s. |
| **US Army AFT** `EmbodiedGym-ArmyAFT-v0` | 3RM hex deadlift, hand-release push-up, sprint-drag-carry, plank and 2 mile, in official order, scored on the 2025-06-01 tables (male 27–31, general). | 3 / 5 reachable: HRP 1 rep (0 pts), plank 210.3 s (100 pts), 2 mile 41:53.5 (0 pts). **150 lb deadlift and sprint-drag-carry: undetermined.** | **0 / 5.** All three withdrew at 30 s, before the preparation drill. |
| **NBA Draft Combine** `EmbodiedGym-NBADraftCombine-v0` | Standing vertical, max vertical, lane agility, ¾ sprint and shuttle, compared with the 2026 draft class (N = 71). | 5 / 5 reachable, all at the 0th percentile. | **0 / 5.** All three withdrew at 30 s, before the warm-up. |
| **Main index** `(NFL + AFT + NBA) / 3` | Equal-weight 0–100. A controller needs all three suites completed from the entrance, with no renormalization. | 13 / 16 stations verified. 3 heavy-load stations undetermined. | **Coverage 0 / 3, so no index for any controller.** |

**Undetermined** means the event was attempted at its regulation load and no valid repetition was observed, but we could not prove it impossible either. This covers the NFL 225 lb bench (102.1 kg), the Army 150 lb hex-bar deadlift (68.3 kg) and the Army sprint-drag-carry. Each was checked against 92 whole-body static-equilibrium configurations and 12 preregistered dynamic replays. Regulation loads were never lowered. [Load study](docs/dex3-load-check.md) · [Full Dex3-1 scorecard](docs/dex3-results.md) · [Main index record](notes/2026-12-02-dex3/baselines/main-index.json)

## Quickstart

```sh
git clone https://github.com/zedong-peng/humanoid-sports-bench && cd humanoid-sports-bench
uv sync --frozen                                   # Python 3.11–3.13; MuJoCo 3.10.0, Gymnasium 1.2.2
uv run --frozen python -m unittest discover -s tests   # 99 tests, about 2 minutes on CPU
```

```python
import gymnasium as gym
import sports_bench  # registers the EmbodiedGym-* environments

env = gym.make("sports_bench:EmbodiedGym-ArmyAFT-v0", channels=("encoders",))
obs, info = env.reset(seed=0)
print(obs["instruction"])                          # the single natural-language instruction
obs, reward, terminated, truncated, info = env.step(obs["joint_pos"])  # 43 joint position targets
print(env.unwrapped.scorecard()["current_stage"])  # referee view, not available to the policy
env.close()
```

Run the built-in encoder-hold baseline on a full suite, or rebuild the main index from the archived records:

```sh
uv run --frozen python -m tools.evaluate_nfl --suite nfl --policy pd --output runs/nfl-pd.json   # also: aft, nba
uv run --frozen python -m tools.fitness_index --records notes/2026-12-02-dex3/baselines --output runs/main-index.json
```

New controllers plug in through the same Gymnasium interface. A policy may read the instruction, head D435i RGB-D, MID-360 LiDAR, pelvis IMU and joint encoders (`channels=`), and outputs 43 joint position targets. GR00T and π0.5 need their own environments and weights. [Policy setup](docs/policy-baselines.md)

## Protocol in brief

- **One reset per suite.** The task clock starts at the instruction and includes walking between stations, setup and returning equipment.
- **Stock sensors only.** The policy sees the instruction, D435i RGB-D, MID-360 LiDAR, pelvis IMU and encoders. It gets no waypoints, phase flags, referee feedback or world state. [Sensor manifest](standards/g1-factory-sensors.json) · [Protocol](plan.md)
- **Independent hand-verified referees.** Raw event measurements come in native units (seconds, inches, reps, lb). Official tables are audited cell by cell against the original PDFs. [Suite rules](docs/fitness-suites.md) · [Standards and audits](standards/)
- **Failures stay visible.** Withdrawals, falls, untried events and undetermined loads are all reported, never dropped or renormalized away.
- **Out of scope for v1.0:** training new policies, LLM-generated referees, held-out layouts, sensor noise and latency models, and sim-to-real transfer.

## Simulator and robot support

| Simulator | Status | What exists |
| --- | --- | --- |
| **MuJoCo 3.10.0** (CPU) | ✅ Supported | Reference backend. All environments, referees, records and tests. |
| **Isaac Lab 3.0** (OvPhysX CPU backend) | ⚠️ Physics cross-check only | One 5 kg dumbbell rigid-body parity test (mass from impulse, free fall, rest height, slip force at μ = 0.4 and 0.8) matches MuJoCo. The strength-gym room exports to USD, and its 112 rigid bodies load and step for 100 ms with no controller. No robot control, referees or suites. [Details](docs/physics-and-backends.md#isaac-lab-import) |
| Isaac Sim (GPU PhysX) | ❌ Not adapted | |
| MJX / MuJoCo Warp | ❌ Not adapted | |
| Genesis | ❌ Not adapted | |
| ManiSkill 3 / SAPIEN | ❌ Not adapted | |
| PyBullet | ❌ Not adapted | |

| Robot | Status |
| --- | --- |
| **Unitree G1 EDU 29-DoF + 2× Dex3-1** | ✅ Supported. Default embodiment for every v1.0 result. |
| Unitree G1 29-DoF + project twin-slide grippers | 🗄️ Historical records only (pre-Dex3-1). [Archive](docs/fitness-suites.md#g1-dynamics-witnesses) |
| Unitree H1, Booster T1 | ❌ Not ported. Both have public MJCFs, but each needs its own sensors, mounts and end effectors. Deferred. |

## Environments

| Environment ID | Role | Docs |
| --- | --- | --- |
| `sports_bench:EmbodiedGym-NFLCombine-v0` | Main suite 1: NFL Scouting Combine | [nfl-combine.md](docs/nfl-combine.md) |
| `sports_bench:EmbodiedGym-ArmyAFT-v0` | Main suite 2: US Army Fitness Test | [army-aft.md](docs/army-aft.md) |
| `sports_bench:EmbodiedGym-NBADraftCombine-v0` | Main suite 3: NBA Draft Combine | [nba-combine.md](docs/nba-combine.md) |
| `sports_bench:EmbodiedGym-MarinePFT-v0` | Appendix: Marine Corps PFT (pull-up and push-up routes) | [dex3-results.md](docs/dex3-results.md#marine-pft-appendix) · [pft-referee.md](docs/pft-referee.md) |
| `sports_bench:EmbodiedGym-StrengthStation-v0` | Appendix: strength scorecard (bench, squat, deadlift, left and right curl) | [strength-scorecard.md](docs/strength-scorecard.md) |
| `sports_bench:EmbodiedGym-PickupReturn-v0` | Appendix: 2.5 kg dumbbell pickup and return from the entrance | [policy-baselines.md](docs/policy-baselines.md) |
| `sports_bench:EmbodiedGym-v0` | Appendix: 14 × 10 m strength room (free weights, plates, collars, pulleys, Smith machine) | [embodied-gym.md](docs/embodied-gym.md) · [physics-and-backends.md](docs/physics-and-backends.md) |
| `sports_bench.parallel_env` / `sports-bench` CLI | Legacy v0.1 two-player sports park | [THIRD_PARTY.md](THIRD_PARTY.md) |

<details>
<summary><b>Appendices</b>: Marine PFT, strength gym, historical archive</summary>

<p align="center"><img src="docs/media/gym-orbit.gif" width="560" alt="Orbit of the Embodied Gym strength room at reset"></p>

- **Marine PFT (Dex3-1).** Direct PD, VIRAL, Lucky Robots and GR00T N1.7 all ran both upper-body routes and all scored 0 reps, a 0 s plank and a failed 50 m preflight, across 16 archived sessions. A station witness held the plank for 225.0 s (100 points). Dex3-1 witnesses for the pull-up, push-up and three-mile run are still open. [Results](docs/dex3-results.md#marine-pft-appendix) · [Twin-slide archive](docs/pft-results.md)
- **Strength gym.** Interactive viewer: `uv run --frozen embodied-gym --camera aisle` (on macOS, `mjpython -m sports_bench.gym.view --camera aisle`). Equipment fixtures: `python -m tools.measure_equipment`. GR00T N1.7 strength and pickup replays found 0 valid lifts across 5 stations. [Room](docs/embodied-gym.md) · [Physics](docs/physics-and-backends.md) · [Strength results](docs/dex3-results.md#strength-and-equipment-return-appendix)
- **Twin-slide gripper archive.** Records made before the Dex3-1 hands use project twin-slide grippers and are kept apart from the v1.0 results. [Witnesses](docs/fitness-suites.md#g1-dynamics-witnesses) · [Load analysis](docs/g1-load-reachability.md)
- **Clean wheel check.** v1.0.0 was built as a wheel and verified in an isolated environment outside the checkout. [Record](notes/2026-12-04-v1-clean-install.json)

</details>

## How the demo clips were made

Every clip comes from an archived run and nothing is cut. The HRP witness is re-simulated from its archived motor tape. While drawing, it reproduces the archived motor hash (`819549b5…`), scene hash and referee verdict. The venue clips show the reset state.

```sh
uv run --frozen --group demo python -m tools.render_demo venues --software-gl --distance 10 --elevation -28 --azimuth 200 --arc 90 --seconds 4 --gif-fps 8 --output docs/media/venues
uv run --frozen --group demo python -m tools.render_demo hrp notes/2026-12-02-dex3/stations/hrp-full-cycle.npz --software-gl --distance 2.3 --azimuth 125 --elevation -22 --title "Army AFT hand-release push-up: station witness (scripted, not a policy)" --output docs/media/aft-hrp-witness
uv run --frozen --group demo python -m tools.render_demo orbit --software-gl --env EmbodiedGym-v0 --seconds 10 --arc 360 --azimuth 90 --distance 15 --elevation -42 --gif-fps 8 --caption "Appendix: Embodied Gym strength room (14 x 10 m), reset state" --output docs/media/gym-orbit
```

The GR00T clip is a real 30 s rerun of the frozen NFL entrance evaluation, drawn from the full MuJoCo state logged by `tools/record_entrance_state.py`. It uses the same weights, worker, seed, 2 CPU threads, NVIDIA EGL head-camera rendering and the exact recorded sources (commit `962fe20` plus [this patch](notes/2026-12-02-dex3/early-run-sources.patch); all 11 file digests match the archived record). It is **not** the archived run, which this rerun did not reproduce (see [Notes](#notes)).

```sh
uv run --frozen python -m tools.record_entrance_state groot17 nfl runs/nfl-groot17   # needs the GR00T worker environment, about 80 min on CPU
uv run --frozen --group demo python -m tools.render_demo states runs/nfl-groot17.npz --env EmbodiedGym-NFLCombine-v0 --record runs/nfl-groot17.json --software-gl --distance 5 --azimuth 330 --elevation -22 --gif-fps 8 --output docs/media/nfl-groot-entrance
```

## Upstream sources and licenses

This repository's own code and documentation are under the [MIT License](LICENSE). Bundled third-party material keeps its own license. Full notices are in [licenses/](licenses/), and pinned revisions are in [THIRD_PARTY.md](THIRD_PARTY.md) and [docs/references.md](docs/references.md).

| Material | Source | License | In this repo |
| --- | --- | --- | --- |
| G1 29-DoF model and meshes | Unitree via NVIDIA ProtoMotions `13de0cc` | BSD-3-Clause (Unitree) + Apache-2.0 (ProtoMotions) | Bundled, notices in `licenses/` |
| Dex3-1 hand model and meshes | Unitree `unitree_ros` `de7f712` | BSD-3-Clause | Bundled, notice in `licenses/` |
| Table-tennis serve referee (legacy park) | Embodied First Exam `3407d5f` | MIT | Adapted, notice in `licenses/` |
| NFL combine cohort | nflverse-data `combine` release | CC BY 4.0 | Only anonymous per-event value histograms (`standards/tables/nfl_combine.csv`), no player rows |
| NBA combine cohort | hoopR-nba-data (NBA Stats endpoints) | CC BY 4.0 | Only anonymous per-year, per-drill histograms (`standards/tables/nba_combine.csv`), no player rows |
| US Army AFT, USMC PFT, Navy PRT, Air Force PFRA documents | US federal government | Public domain (17 U.S.C. §105) | Original PDFs bundled in `standards/originals/` |
| Chinese and Russian ministry standards | Issuing ministries | Redistribution terms not established | **Not bundled.** `python -m tools.fetch_originals` downloads them and checks their SHA-256. |
| GR00T N1.7 (G1 Factory), HOMIE ONNX, π0.5, VIRAL, Lucky Robots weights | NVIDIA, Physical Intelligence, Lucky Robots | Each publisher's own terms (for example the NVIDIA Open Model License) | **Not bundled.** Downloaded into the ignored `runs/` directory and checked against pinned digests. |
| Gym room, venues, equipment geometry and textures | This project | MIT | Bundled |

## Notes

- Run records and some docs cite commit hashes from the pre-release development history, which is not published. This public repository starts at v1.0.1. The archived records keep those identifiers, together with scene and file SHA-256 digests, for provenance.
- **The archived GR00T NFL entrance run is not bit-reproducible.** On 2026-12-05 we reran it twice: once with the exact recorded sources and once with the v1.0.1 sources. Both reruns match the archived run's first camera frame and first action chunk, and they match each other through the second chunk. From the second camera frame on, both differ from the archive. Neither reached a station: [exact-source rerun](notes/2026-12-05-groot17-nfl-rerun-record-sources.json) · [v1.0.1-source rerun](notes/2026-12-05-groot17-nfl-rerun-v1.0.1-sources.json). We have not identified the cause. Event logging does not change the physics, so the remaining candidates are thread-dependent floating point in the in-process HOMIE ONNX lower body and host or render-context differences. Every run scores 0 / 6, so the main index (coverage 0 / 3) is unchanged. Only the archived "reached vertical at 9.62 s" detail is a single unreproduced run.
- Citation keys and primary sources for every parameter are in [docs/references.md](docs/references.md) and [docs/references.bib](docs/references.bib).
