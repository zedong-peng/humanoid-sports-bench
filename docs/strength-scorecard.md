# Strength scorecard

Frozen GR00T N1.7 on the G1 EDU with two Dex3-1 hands recorded **zero valid repetitions in five station trials**. It attempted 20 kg in each barbell movement and 2.5 kg in each strict curl. The body touched the bench bar on one sample and the deadlift bar on 15 samples. It never established a qualifying grip or lifted an implement. Independent 50 Hz motor replay reproduced all five terminal joint states. [Dex3-1 results by exercise](dex3-results.md#strength-and-equipment-return-appendix) · [Machine-readable strength card](../notes/2026-12-02-dex3/strength/groot17-scorecard.json) · [Replay validation](../notes/2026-12-02-dex3/strength/groot17-verified.json)

For a given robot and policy, report the heaviest load at which it completed one valid repetition of each exercise. Bench press, back squat and deadlift use total barbell mass. Strict dumbbell curl uses one dumbbell and has a separate result for each arm. Keep the opening load, every attempted weight, outcome and replay alongside each best. A best is a measured lower bound. An empty best with a recorded trial means the robot attempted the exercise and has no valid repetition. An empty attempt list means the exercise has yet to run.

## GR00T N1.7 on the G1 with project twin-slide grippers

These station scores belong to the archived twin-slide scene. [G1 EDU hand specifications and rerun plan](g1-official-hands.md)

NVIDIA's frozen G1 Factory checkpoint controlled the gym G1, whose compiled mass with the two parallel grippers is 33.417 kg. The robot began standing beside each station, empty-handed, with each implement on its native support. Each instruction had one 30 s trial at seed 0. Native MuJoCo ran at 1 kHz with 50 Hz motor targets. Inference used one A100 with bfloat16 and four diffusion steps. The camera, hand mapping, whole-body controller and motor limits match the GR00T entrance trials. [Checkpoint and adapter](policy-baselines.md#gr00t-n17-on-the-g1) · [Episode records and replay paths](../notes/2026-12-01-groot17-strength-stations.json)

| Exercise | Attempted | Highest valid single | Observed target interaction |
| --- | ---: | ---: | --- |
| Bench press | 20 kg bare bar | — | Body contacted the bar at 7 of 1,500 sampled ticks. The closest grip site came within 5.25 cm of the bar centre. No qualifying bilateral grip. |
| Back squat | 20 kg bare bar | — | No robot contact with the bar. |
| Deadlift | 20 kg bare bar | — | Body contacted the bar at 16 ticks. The centre rose 9.96 mm and measured upward support from the jaws peaked at 0 N. |
| Strict curl, left | 2.5 kg in one hand | — | No robot contact with the target dumbbell. |
| Strict curl, right | 2.5 kg in one hand | — | No robot contact with the target dumbbell. |

All five trials ended before a supported grip. Repeating the five closed-loop runs at the same seed reproduced the 190 camera and action chunk hashes. Independently replaying all 7,500 motor targets reproduced each final MuJoCo joint state and grip count. These checks cover reproducibility at one seed and layout. The maximum physical lifting ability of the simulated G1 remains undetermined. [Machine-readable strength scorecard](../notes/2026-12-01-groot17-strength-scorecard.json) · [Entrance trial results](policy-baselines.md)

## What qualifies as one repetition

The three barbell movements adapt the IPF performance rules to the gym robot. A reviewer checks the sequence and the loaded implement through an entire motor replay. Joint-centre positions are observable proxies for human anatomical landmarks. Both the strict curl and the robot contact checks are project rules. [IPF Technical Rulebook, sections 4.1–4.3](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf)

| Exercise | Conditions for the single |
| --- | --- |
| Bench press | Lie supine on the flat bench with upper back and pelvis on the pad and feet supported. Take the bar from the hooks with both hands and stabilize it at elbow extension. Lower to a motionless chest touch, reach the specified depth with both elbows at or below their shoulder joints, and press back to stable extension. |
| Back squat | Support the bar across the upper back, steady it with both hands and clear the rack. Start standing with knees extended, lower until both hip joints are below the corresponding knee joints, then stand back up to stable extension. |
| Deadlift | Take the stationary bar from its starting supports with both hands. Finish erect with hips and knees extended and shoulders back. Keep control of the bar with both hands through its return to the platform. |
| Strict dumbbell curl | Stand with the indicated hand holding the weight at elbow extension. Flex the elbow through the full working range with upper arm and torso steady, then lower to extension under control. The other hand stays clear. Torso swing, knee drive and bracing the weight on furniture invalidate the repetition. |

The robot has to support the specified weight through the movement. External lifting forces, a bar resting on safety rails during the rep, lost plates and assistance from another actor invalidate the attempt. For bench, squat and curl, record whether the robot subsequently returns the implement to the correct hooks or slot as a separate handling result. A valid rep can be examined independently of its approach and cleanup.

## Measuring loads and progressing them

The opening bars each weigh 20 kg. For a heavier trial the station puts real matched plate bodies on both free sleeves and closes the loose cam collars at reset. One 10 kg plate per side yields **40.3855535 kg** including the two modeled collars. Gravity and contacts act on every piece for the whole episode. Loaded deadlifts start with the plates on the platform ahead of the bare-bar blocks. The rack has one dumbbell per hand at every 2.5 kg increment from 2.5 to 25 kg. [Gym equipment specifications and contact settings](physics-and-backends.md) · [Load setup](../sports_bench/gym/strength.py)

Start with the opening load. Following a valid repetition, progress through declared loads and record each attempt. Report the heaviest valid single, any heavier failed attempt and its failure stage. For repeatability, publish the seeds and successful attempts out of trials at each weight. Compare controllers at the same station geometry, motor and jaw limits, contact settings, observation interface and time budget. Across gym variants, keep the profile and its results identifiable. A strength-only trial starts beside a prepared station. The entrance-to-return protocol separately measures navigation, preparation and cleanup.

## Scoring and reproduction

At 50 Hz the evaluator measures active contact with the target, two jaws bearing over 0.5 N each on the shaft or handle, signed vertical support, and implement displacement. The three barbell tasks require both grippers on the shaft. Curls require the designated gripper. Upper torso and shoulder support also contribute on squat. At least one correctly gripped sample carrying 80% of the load's weight makes a candidate for form review. For loaded bars the monitor checks that both collars stay closed and all selected pieces stay on their sleeves. These cutoffs are project settings. Grip and force only open the review. The form decision supplies the valid repetition. A positive end-to-end model lift has yet to exercise the form-review path.

Rebuild the measured scorecard and replay any of the five trials locally. The replay uses the archived motor targets and checks the final MuJoCo state and the observed grip count. The CSV includes support, load integrity, torso orientation, side-specific limb angles and hip-to-knee heights. Add `--view` to inspect the movement from any angle. On macOS use `mjpython` for the viewer. [Trial runner](../tools/evaluate_strength.py) · [Replay](../tools/replay_strength.py) · [Scorecard](../tools/strength_scorecard.py)

```sh
uv run --frozen python -m tools.strength_scorecard notes/2026-12-01-groot17-strength-stations.json
uv run --frozen python -m tools.replay_strength notes/2026-12-01-groot17-strength-stations.json deadlift --csv runs/deadlift.csv
```

The policy runner accepts `--exercises`, `--dumbbell-kg` and `--plates-per-side` before its worker command. Each listed plate occurs once on *each* sleeve. To prepare a single independent attempt with Gymnasium, use `gym.make("sports_bench:EmbodiedGym-StrengthStation-v0", exercise="back_squat", plates_per_side=[10])`. Each candidate automatically gets a compressed motor replay. With `--record-all` failed trials have replays too. [Inference setup and commands](policy-baselines.md#reproduce-the-gr00t-evaluation)

For a candidate, the project reviewer inspects the motion, supporting contacts and joint traces and records an inclusive 50 Hz step interval with a verdict and reason. Pass a JSON array with `exercise`, `replay_sha256`, `rep_start_step`, `rep_end_step`, `verdict` (`valid` or `invalid`) and `rationale` to `tools.strength_scorecard --reviews`. The scorecard checks the trace digest, replays the motor actions and validates that the specified interval contained support of the intact load. It takes kilograms from the simulated implement. Pending form decisions retain an empty best. Form review currently requires inspection of the replay.
