# References and provenance

The BibTeX file includes papers with DOI or arXiv identifiers, product specifications with model names, versioned technical rules, and software releases or pinned revisions. Online specification and software notes carry their access date. Use the keys below in a paper, for example `\cite{wolverson-hex,rogue-training-plates,ipf-rules-2026}`. [Download the bibliography](references.bib)

| Claim or part of the benchmark | BibTeX keys |
| --- | --- |
| Dumbbell dimensions by mass and exposed handle length | `wolverson-hex` |
| Alternative commercial grip diameters, used to document uncertainty | `rogue-hex-comparison` |
| Two-tier rack arrangement and commercial bench layout | `hs-dumbbell-rack`, `hs-olympic-bench` |
| Olympic bar and bench dimensions, collar rules, best valid single, squat depth, bench press and deadlift form | `ipf-rules-2026`, `ipf-revisions` |
| Bumper outside diameter, bore, mass classes and individual thicknesses | `rogue-training-plates` |
| Training collar width and pair mass | `rogue-hg2-collars` |
| Eccentric quick-release cam, resilient mounting and over-centre stop | `strnad1997collar` |
| Vertical 100 lb hold, comparison across Lock-Jaw models | `king-collar-hold` |
| 10 mm × 110 mm stack pin dimensions | `lifemaxx-lmx60a` |
| Frozen G1 visual student, lower-body controller and inference configuration | `he2025viral`, `ben2025homie`, `viral-release` |
| Frozen G1 walker, right-arm reacher and reference MuJoCo controller | `lucky-g1-challenge` |
| G1 Factory N1.7 weights, processor, 40-step action grouping and Arena balance controller | `groot17-factory`, `g1-factory-code`, `isaac-groot-n17`, `arena-homie`, `qwen3vl-config` |
| Related GR00T G1 box model and more recent G1 loco-manipulation results | `groot-arena-g1`, `yang2026zerohlm` |
| Pulley ratio, two stack capacities and machine envelope | `lf-op-dap` |
| Selector operating sequence with the stack at rest and pin seated | `lf-op-dap-manual` |
| Smith guide inclination, starting resistance, machine envelope, hook count and storage horns | `hs-smith` |
| Physical G1 model, source meshes and accompanying license notices | `protomotions-g1` |
| Native contact solver, runtime and friction semantics | `todorov2012mujoco`, `mujoco310`, `mujoco-contacts` |
| Isaac Lab framework, tested release and backend architecture | `isaaclab-paper`, `isaaclab300`, `isaac-backends` |
| MJCF-to-USD conversion, exact converter, import procedure and solver differences | `isaac-mjcf`, `mjcf-usd041`, `isaac-import-guide`, `isaac-solver-differences` |
| OvPhysX mass, poses and external wrenches used by the independent CPU calibration fixture | `isaac-ov-rigid`, `isaac-ov-view` |
| Single-agent training API and multiplayer park API | `gymnasium-paper`, `pettingzoo-paper`, `parallel-api` |
| Human barbell measurements and allometric comparisons in the original park protocol | `isenmann2026allometry` |
| Table-tennis service rules and athletics technical references in the original park protocol | `ittf2026`, `worldathletics` |
| Released benchmark, code, reused table tennis referee, match, clean and jerk and tournament format | `embodied-exam-paper`, `embodied-exam-code`, `embodied-serve`, `embodied-table`, `embodied-clean`, `embodied-tournament` |
| Prior humanoid sports environments | `smplolympics-paper`, `humanoid-olympics` |
| Prior examples of reporting the agent's action interface | `aa-robotics-sim`, `claude-robotics`, `cua-eval` |

The 14 × 10 m floor plan, rack placement, 28 mm dumbbell grip diameter, nominal friction coefficients, action thresholds and park rally target were chosen for this benchmark. Source papers and manufacturer sheets do not supply these values. The measured slip brackets, drop distances, jaw loads and fixture successes are project results. The source scene hash, simulator versions and measurement methods identify the runs. [Mechanical fixture results](../notes/2026-12-01-v03-gym-mechanics.json) · [Cross-engine results](../notes/2026-12-01-physics-backends.json)

For additional equipment, record the source and product code, units, reference points and the dimensions actually taken from the source. Record a fit, interpolation or project choice alongside the component. Keep measured values and trial settings in the run record. Asset and software redistribution terms are tracked in [Third-party notices](../THIRD_PARTY.md).

The training collars combine the HG 2.0 mass and width with an eccentric-cam design based on Strnad's patent. Cam dimensions, pad stiffness and grip friction are simulation parameters. The OP-DAP specification supplies the pulley ratio and stack capacity. The 10 mm pin diameter and 110 mm usable length match the Lifemaxx LMX60.A. Guide, hole clearances, row pitch and spacer contacts are local geometry. Axial retention, handle force and stroke are measured on the assembled MuJoCo scene. [Model parameters and limits](physics-and-backends.md#collars-and-stack-selectors) · [CPU fixture record](../notes/2026-12-01-v05-equipment.json)

## Fitness suites

| What the source establishes | BibTeX key |
| --- | --- |
| Marine event form, age groups, choices, caps, classifications and 2026 supplement | `suite-pft`, `marine-pft-2026` |
| Chinese adult instrument protocols, grades and movement scores | `suite-cn-adults` |
| Army, Navy and Air Force performance tables and age/sex groups | `suite-aft`, `suite-navy`, `suite-air` |
| Army AFT equipment, five-event order, small-group rest and official session clock | `aft-atp-2026` |
| Army-linked human demonstrations for all five AFT events and 2026 field footage | `aft-field-films`, `aft-buchanan-2026` |
| NFL tests and provenance of the historical player distribution | `nfl-combine`, `nflverse-combine` |
| School grade-level scores, national athlete grades and Russian classification | `suite-school`, `suite-athletics`, `suite-weightlifting`, `suite-evsk` |
| Frozen CPU model used to synthesize a candidate PFT referee | `qwen-pft-0p5b` |
| Human Marine fitness-test demonstrations and running gait | `usmc-hybrid-film`, `usmc-plank-film`, `usmc-ocs-film`, `cmu-subject9` |
| Approved lift form, observed human motion and fitness background | `ipf-rules-2026`, `mm-fit`, `who-fitness`, `strengthlevel`, `powerlifting-norms` |
| G1 stock sensors, mounts, RGB-D and LiDAR modes | `g1-factory-spec`, `g1-factory-urdf`, `g1-lowstate`, `g1-head-camera`, `d435i-technical`, `d435i-usb-profile`, `livox-mid360`, `livox-channels` |
| Future robot models and upper-body policy reference | `h1-mjcf`, `t1-mjcf`, `openpi-reference` |
| Professional combine rules, cohort scope and published NBA results | `nfl-drills`, `nfl-2021-format`, `nba-2026-program`, `nba-history`, `hoopr-combine`, `nba-2020-format` |
| NFL field and bench scheduling, apparatus and bar technique | `nfl-general-schedule`, `patriots-standing-reach`, `nfl-dash-attempts`, `nfl-shuttle-start`, `vertec-ruler`, `nfl-bench-form`, `rogue-45lb-bar`, `rogue-lb-plates` |
| Human Combine video, official results and independent agility timings | `nfl-film-forty`, `nfl-film-vertical`, `nfl-film-bench`, `nfl-film-cone`, `nfl-film-shuttle`, `heeney-agility` |
| RealSense per-resolution minimum depth | `d400-manual` |

The source catalog records the original file digests and the provenance of rendered chapter extracts. [Standards and scoring tables](../standards/) · [Complete-suite protocol](fitness-suites.md)

The NBA court follows the league's playing dimensions. The 2026 program establishes the drill list. Cui et al. describe the bilateral standing reach, jump procedures, lane circuits and historical recovery periods. Milan et al. document the 75 ft sprint and best-of-three shuttle. Timing-supplier and broadcaster footage is indexed for all five drills. BibTeX keys are `nba-court`, `cui2019combine`, `milan2019combine`, `nba-court-film` and `nba-jump-film`. [Human movement references](../standards/nba-motion.json) · [Bibliography](references.bib)

The free-root field witnesses use Unitree's frozen 29-DOF velocity policy, its interleaved joint order, five-frame per-term observation histories and manufacturer PD gains. Its published forward command range tops out at 1.0 m/s. The witness records any extrapolated speed command. The G1 product table gives approximate arm loads of 2 kg for G1 and 3 kg for G1 EDU, which depend on extension posture. The benchmark has a separate jaw attachment and position servos. BibTeX keys are `unitree-velocity-field-witness` and `unitree-g1-rated-load`. [Velocity release](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) · [Product table and footnote 2](https://www.unitree.com/g1/)

The timed sprint witness and one prone-start recovery attempt use the authors’ frozen 50 Hz MJAmp checkpoint. The publisher supplies four 96-value chronological frames and joint-order targets. The adapter translates the requested torque through the benchmark's existing bounded servos. BibTeX keys are `lu2026amp` and `ccrp-mjamp-field`. [Paper](https://arxiv.org/abs/2605.18611) · [Checkpoint and deployment code](https://github.com/ccrpRepo/wbc_fsm/tree/4b9afa27ad4eeab8e95584c67c91275b9831fc4d) · [CPU adapter](../tools/amp_station_gait.py)

The whole-body load checks read 29 motor limits from the pinned Unitree URDF and MJCF. Both give 25 Nm at the shoulder and elbow and 5 Nm at wrist pitch and yaw. The URDF sets the ankles and waist roll/pitch to 35 Nm, while the MJCF motors allow 50 Nm. Both specify 88 Nm hip roll. The native sports scene permits 139 Nm hip roll. Its four slide jaws have separate 28 N actuators. The per-joint manifest includes both original file digests. BibTeX keys are `g1-factory-urdf`, `unitree-g1-effort-mjcf` and `mujoco-contacts`. [Manufacturer URDF](https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/g1_description/g1_29dof.urdf) · [Manufacturer MJCF](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1/g1_29dof.xml) · [Extracted limits](../standards/g1-joint-effort.json)


## Factory G1 hands

| Evidence | BibTeX keys |
| --- | --- |
| G1 versus EDU, Dex3-1 payload test and physical motor specifications | `unitree-g1-rated-load`, `unitree-dex3-spec` |
| Dex3-1 native joint limits, mass and independent MuJoCo implementation | `unitree-dex3-mjcf`, `unitree-dex3-urdf`, `menagerie-g1-hands` |
| Inspire DFX, DFQ and FTP model identities, linkages and force measurement definitions | `inspire-dfx-spec`, `unitree-dfx-service`, `inspire-dftp-spec`, `inspire-selection-v17`, `unitree-inspire-dfq`, `unitree-inspire-ftp` |
| Dex1-1 jaw force, motor and G1 assembly | `unitree-dex1-spec`, `unitree-dex1-g1` |
| Revo 2 force and degrees of freedom, G1 integration and the modeled joints | `brainco-revo2-spec`, `brainco-revo2-g1`, `unitree-brainco-urdf` |

The pinned CPU fixture records both models’ XML and mesh hashes, each finger’s response and saturation in both directions, and six positive and six negative tip-contact controls per model. [Hardware comparison and migration](g1-official-hands.md) · [Raw measurements](../notes/2026-12-02-official-hands.json)

The 0.5 kg fixed-wrist dynamic fixture uses the manufacturer's Dex3 motor command from `unitree-dex3-lowcmd`. [Full calibration and controls](g1-official-hands.md#manufacturer-grasp-load-reproduction)

For the official-hand reruns VIRAL selects one of the two released seven-joint postures by the sign of each action (`viral-finger-primitive`). The joint names and both postures come from the verified checkpoint configuration. [Upstream action dispatch](https://github.com/NVlabs/GR00T-VisualSim2Real/blob/92bf0863d4a9b6ee29849736152b7769bd45c49c/gr00t/rl/envs/base_task/finger_primitive_base.py)
