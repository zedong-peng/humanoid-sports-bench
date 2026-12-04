# Original loads on the G1 EDU with Dex3-1 hands

The loaded NFL bench, Army deadlift and Army sprint-drag-carry each have **undetermined reachability** on this embodiment. We tested the original equipment in gravity after both hands retained a free 0.5 kg cylinder palm down and palm left. All station attempts used the same joint drives as the field suites. [Manufacturer-load reproduction and sensitivity](g1-official-hands.md#manufacturer-grasp-load-reproduction)

| Event | Dynamic attempt on regulation equipment | Configurations admitted to whole-body equilibrium | Reachability |
| --- | --- | ---: | --- |
| NFL 225 lb bench press | The bar weighed 102.058 kg. It stayed on the hooks in all four attempted wrist orientations. | 10 of 36 | Undetermined. [Bar and hook contacts](../notes/2026-12-02-dex3/stations/bench-hook.json) · [36 configurations](../notes/2026-12-02-dex3/statics/bench.json) |
| Army 150 lb three-repetition deadlift | The assembly weighed 68.266 kg, including its clips. The largest rise of the bar centre was 5.5 mm. The judge accepted zero sets. | 8 of 28 | Undetermined. [Lift attempt](../notes/2026-12-02-dex3/stations/mdl-cradle.json) · [28 configurations](../notes/2026-12-02-dex3/statics/mdl.json) |
| Army sprint-drag-carry with two 40 lb kettlebells | Each bell weighed 18.144 kg. The longest observed interval with both bells held upright and clear of the floor was 0 s across four approaches. The separate full-course attempt failed to establish a legal starting posture. | 17 of 28 | Undetermined. [Both bell base heights](../notes/2026-12-02-dex3/stations/bells-palm.json) · [Full course start](../notes/2026-12-02-dex3/stations/sdc-course.json) · [28 configurations](../notes/2026-12-02-dex3/statics/sdc.json) |

## Contact and equilibrium

We fitted four geometries at each position along the modelled load paths, giving 92 configurations. The opposed grasp wraps all three digits. The hook leaves the thumb open. The cradle rotates the wrist and brings the handle towards the palm. The palm-bearing fit puts the handle closer to the heel of a partly open hand. Each record includes the achieved palm normals, contacted finger or palm surfaces, body pose, interfering geometry and the admission decision. For the bench the path spans the rack lip, upper position over the chest and lowering to the chest. For the hex bar and bells it spans pickup through rise. A return stroke traverses the same static positions. The bell check addresses the pickup component of the SDC. A complete time also requires the other four legs and the loaded carry. [Configuration construction](../tools/dex3_load_paths.py) · [Path checkpoints](../tools/load_path_feasibility.py)

| Original load | Opposed | Hook | Cradle | Palm bearing |
| --- | ---: | ---: | ---: | ---: |
| Bench, accepted / fitted | 4 / 9 | 3 / 9 | 0 / 9 | 3 / 9 |
| Hex bar, accepted / fitted | 4 / 7 | 4 / 7 | 0 / 7 | 0 / 7 |
| Kettlebell pair, accepted / fitted | 7 / 7 | 7 / 7 | 3 / 7 | 0 / 7 |

The screening uses bilateral load contacts, legal floor or bench support, interfering contacts and a 2 mm penetration tolerance at the candidate contacts. The solver checks free-root balance, all 43 native motor limits, individual free-load force and moment balance, friction cones and the support polygon. Body torques use the common limits from the industrial URDF and MJCF. The finger drives use the manufacturer's 2.45 N·m thumb-abduction limit and 1.40 N·m for each remaining joint, together with the position-servo target range. An inner friction-cone solution certifies a load fraction at a single sampled posture. The outer relaxation permits passive joint-limit reactions and reports a posture-specific bound. [Joint effort sources](../standards/g1-joint-effort.json) · [Contact and solver implementation](../tools/whole_body_equilibrium.py) · [Hand joint efforts](g1-official-hands.md)

Across the admitted samples the highest inner-certified fractions were 2.75% for the bench, 11.30% for the hex bar and 7.33% for the bells. The largest outer fractions were 4.22%, 30.44% and 35.28%, respectively. These extrema describe the searched contact configurations. Other joint postures, hand placements, rolling contacts and dynamic transfers remain open. Neither the single factory test nor this finite search gives a maximum hardware payload. The 59.2 N pinch value belongs to the archived twin-slide fixture. [Earlier attachment and conditional bounds](g1-load-reachability.md)

For reproduction, run `python -m tools.dex3_load_paths EVENT --output FILE`, with `EVENT` equal to `bench`, `mdl` or `sdc`. The original dynamic wrist-angle trials are stored separately as `bench-*`, `mdl-*` and `bells-*`. Their JSON records give the actual angles in degrees. [Station traces](../notes/2026-12-02-dex3/stations) · [Solver records](../notes/2026-12-02-dex3/statics)

## Bounded dynamic follow-up

The six targets below were selected on 2 December 2026 before their dynamic replays. Indices are zero-based positions in the original 92-configuration archive. The one-day window runs from 08:32 UTC on 2 December to 08:32 UTC on 3 December. Each apparatus keeps its regulation mass throughout.

| Event | Selected configurations | Reason |
| --- | --- | --- |
| Bench | 7, opposed at descent 4, and 4, opposed at descent 1 | Highest inner supported fraction and the closest admitted position to the rack. Every admitted hook and palm-bearing configuration has zero outer supported fraction. |
| Deadlift | 3, opposed at lift 2, and 0, opposed at the floor | Highest inner supported fraction and highest outer fraction, respectively. The latter is an original-load floor start. |
| Sprint-drag-carry | 6, opposed at raise 5, and 15, cradle at raise 0 | Highest inner supported fraction, plus the highest outer fraction in a second grip family. |

Each selected posture gets an exact-state release in gravity and a continuous motor attempt from regulation equipment at rest. Only the latter can establish a station witness, and the kettlebell pickup separately diagnoses a necessary stage of the full sprint-drag-carry. Each trial records the source row, initial masses and poses, elapsed time, load displacement, contacts, actuator use and any applied external input. The follow-up uses the archived configurations without fitting additional grips. [Bench samples](../notes/2026-12-02-dex3/statics/bench.json) · [Hex-bar samples](../notes/2026-12-02-dex3/statics/mdl.json) · [Kettlebell samples](../notes/2026-12-02-dex3/statics/sdc.json)

### Follow-up results

All twelve specified replays finished. Each used the archived 43 joint coordinates, the matching scene and native motors. The six attempts starting from regulation supports command the original archived intermediate poses through the full lift sequence. The other six release the exact selected root, joint and payload poses in gravity for 2 s. The recorded peak applied external force or generalized input was zero in every replay. [Replay implementation](../tools/dex3_selected_loads.py)

| Event | From regulation supports | From the selected configurations | Decision |
| --- | --- | --- | --- |
| Bench | Both 8.20 s attempts produced bilateral grasp for at least 1.19 s. The 225 lb bar stayed on the hooks. | Neither bar rose above its release height. | Undetermined. [Four trials](../notes/2026-12-02-dex3/stations/selected-bench.json) |
| Deadlift | In each trial the referee started two attempts and recorded zero reps after grip loss. The maximum centre rises were 0.01 and 2.02 mm. | Neither configuration produced a held lockout. | Undetermined. [Four trials](../notes/2026-12-02-dex3/stations/selected-mdl.json) |
| Sprint-drag-carry | The two pickup attempts recorded 0 s with both bells gripped upright and clear. The initial full-course attempt remains separately available. | Releasing the already raised bells gave 0.190 s and 0.056 s of bilateral airborne grip. Gravity then returned the loads towards the floor. These intervals begin with pre-positioned bells. | Undetermined. [Four trials](../notes/2026-12-02-dex3/stations/selected-sdc.json) · [Full-course attempt](../notes/2026-12-02-dex3/stations/sdc-course.json) |

This closes the preregistered six-target search. The failed attempts leave the G1-wide feasibility question open for all three events.
