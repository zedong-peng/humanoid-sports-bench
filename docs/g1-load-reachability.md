# Appendix · Regulation loads on the G1 with project twin-slide grippers

**Hardware scope.** Every rollout, static configuration and bound below uses the project’s two powered slide pads per hand. The 59.19 N bound applies only to static suspension between their inner faces. Reachability of the 225 lb bench, 150 lb deadlift and dual 40 lb kettlebell carry on the official G1 EDU Dex3-1 hand remains undetermined. [Official hand measurements and rerun plan](g1-official-hands.md)

The NFL bar weighs 1001.19 N. The Army 150 lb lane weighs 669.69 N including its two collars. Each 40 lb kettlebell weighs 177.99 N. These original masses are present in every dynamic attempt. The static search varies only the right-hand side of the equilibrium equations to measure how much of each load a configuration can support. [NFL apparatus](nfl-combine.md) · [Army apparatus and revision history](army-aft.md#hex-bar-hand-clearance) · [Manufacturer effort tables](../standards/g1-joint-effort.json)

## Measured outcomes

| Event | Original-load dynamics | Reachability status |
| --- | --- | --- |
| NFL 225 lb bench | Starting from a refined rack pose, the G1 established the required body support and bilateral grip. The bar gained 0 mm and stayed on the hooks. No official count. | One seated configuration supports at least 91.9% in static equilibrium. Its relaxed upper bound still admits the full weight. The continuous unrack, locked start, chest touch, press and rerack remain open. [Motor replay](../notes/2026-12-02-loads/bench-bearing-dynamics.json) · [Friction-cone refinement](../notes/2026-12-02-loads/bench-cone-refinement.json) |
| Army 150 lb deadlift | Two legal starts on the corrected hex bar, two grip releases, 0 lb credited. | A complete three-repetition trajectory and an all-posture exclusion remain open. [Original-weight replay](../notes/2026-12-02-aft/mdl-150-v5.json) |
| Army sprint-drag-carry | The tested controller did not reach the first turn. In a separate pickup trial both 40 lb bells remained grounded. No official finish time. | Pickup, sustained bilateral carrying, turn and replacement remain open on the continuous route. [Course trace](../notes/2026-12-02-aft/sdc-recovery.json) · [Instrumented pickup](../notes/2026-12-02-aft/sdc-carry.json) |

These are unranked physical attempts. The instruction leaderboard records the events each frozen controller actually reached. The three events have no certified hardware-limit zero. [Suite scorecard](fitness-suites.md#g1-dynamics-witnesses)

## Whole-body equilibrium

At each candidate the solver balances the unactuated six-axis pelvis and all 33 motor coordinates at zero velocity. Each unsupported bar has its own six wrench equations. The two kettlebells have separate six-axis balances and share the same load fraction. The floor, allowed bench surfaces and hand contacts exert unilateral forces at native collision positions. Reactions at the hooks, at the plates on the ground or under the bells are unavailable to the load solve. Each hand can exert force through its wrist housing, rigid jaw mount and two slide pads. The tests independently catch an unsupported second load and a load tipping the robot beyond both feet. [Equations and cone solver](../tools/whole_body_equilibrium.py) · [Analytical regression cases](../tests/test_whole_body_equilibrium.py)

The inner approximation uses admissible native motor commands, the tighter of the two manufacturer effort tables, per-jaw force limits, and a nonnegative contact wrench inside each native elliptic friction cone. It requires the projected combined centre of mass within the hull of the actual support points. The outer bound uses the more permissive native motor capacities, dry friction and unilateral joint-stop reactions near an end stop. It allows the full support wrench of the feet and bench, including shear reactions at their different heights. Supporting hyperplanes of the friction cone tighten this upper bound. A numerical solver failure is recorded as unknown. A positive static capacity is a force-balance result at one geometry. The motor rollout still has to establish each legal contact, take the full load and satisfy the referee. [Solver](../tools/whole_body_equilibrium.py) · [Manufacturer URDF](https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/g1_description/g1_29dof.urdf) · [Manufacturer MJCF](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml)

The search includes parallel, oblique, edge-bearing and palm-up grips. It samples rack clearance, proposed lockout, lowering and chest height for bench, floor to standing height for deadlift, and floor to upright side carry for the bells. Station checkpoints are targets. Each file records achieved geometry. Candidate construction also tests one-foot support at two carry heights. Further fits move the two arms independently, allow both jaws to slide, and move the waist and floating base. The bench rack solution put 489.7 N and 438.7 N of normal force through the two rigid mounts and zero normal force on one pad of each hand. Its static capacity therefore describes load bearing with relaxed positive-grip requirements. The physical referee checked all four loaded pads during the subsequent motor trial. The contact audit admits candidates only with bilateral pads, the required supports, contact overlap at most 2 mm and no deeper collision with other objects. The 2 mm threshold is a search tolerance. The archives retain rejected configurations and solver failures. Grip roll, changes of grasp, asymmetric whole-body paths and dynamically accelerated maneuvers still contain unexamined alternatives. [Path construction](../tools/load_path_feasibility.py) · [Independent-arm fits](../tools/refine_load_contact.py) · [Contact audit](../tools/bearing_load.py)

The current search recorded 1,073 configurations. The 663 native deadlift samples are successive 2 ms frames from the two attempts. Successive frames share almost the same posture, so counts describe trajectory coverage. The recorded upper bound reached the 100% search cap at one admissible bench configuration. One admissible kettlebell configuration returned a numerical failure. [Machine-readable totals](../notes/2026-12-02-loads/summary.json)

| Event | Configurations | Passed the geometric screen | Largest verified static load fraction | Largest solved relaxed upper bound in the screened sample |
| --- | ---: | ---: | ---: | ---: |
| Bench | 160 | 28 | 91.9% | At least the 100% cap in one relaxation |
| Deadlift | 781 | 666 | 17.6% | 17.6% |
| Paired kettlebells | 132 | 38 | 33.0% of each bell | 33.0% across 37 solved bounds |

## A limit that holds for every posture of one grasp

For a shaft held only between the opposed flat inner faces, with the jaw slides away from their end stops, each slide has to resist its pad's total normal force. In a static hold the 28 N motor plus the most favorable direction of gravity on its 19 g moving pad allow at most 28.1864 N per pad. The coefficient of tangential friction is 1.05. If the two normal forces are $n_1$ and $n_2$, their axial components oppose one another and their tangential result is at most $1.05(n_1+n_2)$. Maximizing the resultant over the four corners of the allowed normal-force rectangle gives **59.19 N per hand** and **118.38 N for two hands**, in any orientation. This rules out pure inner-face suspension for all three regulation loads across the whole robot posture space. Bearing on a rigid palm or an edge changes the direction and point of force transmission. The search includes these alternatives. The manufacturer describes its approximate arm payload as dependent on extension posture. [Contact model and 28 N actuators](../sports_bench/data/gym.xml) · [Unitree product table, note 2](https://www.unitree.com/g1/)

The old arm-only estimate used the same 0.015 threshold for proximity to rotary and slide joint stops. Each slide has only 0.024 m of travel, so that calculation omitted the effort inequalities of all four jaws in every pose. It is retained as a deliberately loose historical relaxation. The present solver constrains all slide motors and relaxes the passive stop reaction only near the corresponding end of travel. [Earlier bound](../tools/static_grasp_capacity.py) · [Whole-body solver](../tools/whole_body_equilibrium.py)

## Reproduction

The compressed JSON archives contain native joint coordinates, floating-base and payload poses, the contact classifications and equilibrium results. Each records the scene and solver digests. Running the numerical verifier against the six current archives checks the inner solutions against joint limits, contact cones, equilibrium residuals and support-hull margins and reconstructs the summary. The earlier hex bar has its own archive and scene digest. [Current numerical summary](../notes/2026-12-02-loads/summary.json) · [Verifier](../tools/verify_load_results.py) · [Superseded hex-bar configuration](../notes/2026-12-02-loads/superseded-mdl-v4.json.gz)

```sh
python -m tools.verify_load_results notes/2026-12-02-loads/load-audit-bench.json.gz \
  notes/2026-12-02-loads/v5-load-audit-{mdl,sdc}.json.gz \
  notes/2026-12-02-loads/refined-audit-{bench,mdl,sdc}.json.gz --output summary.json
python -m tools.aft_hrp_replay notes/2026-12-02-aft/hrp-full-cycle.npz --output hrp.json
```
