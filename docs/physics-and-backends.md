# Dimensions, contact and engine support

The room has a project-defined 14 × 10 m floor plan. The entrance, aisle, rack placement and station approach coordinates are design choices. The following dimensions describe the simulated hardware at rest.

| Equipment | Specification used in the model |
| --- | --- |
| Hex dumbbells | Ten pairs, 2.5–25 kg. Overall length, height across the flats and 115 mm exposed grip length follow the published dimensions for each mass. The 5 kg dumbbell measures 235 × 100 mm. The straight 28 mm grip diameter, chamfers and split of mass between grip and heads are project approximations. [Wolverson Rubber HEX](https://wolverson-fitness.co.uk/products/rubber-hex-dumbbell-pairs-2) |
| Free bar and flat bench | Bare bar 20 kg, length 2.20 m, shaft 28 mm, sleeves 50 mm and 1.31 m between collar faces. Pad 1.40 × 0.315 m with its top at 0.44 m. Clear distance between the cup beds is 1.113 m. Cup heights span 0.75–1.10 m in 0.05 m increments at reset. These dimensions fall within the cited IPF ranges. Competition collars and hardware certification remain outside this model. [IPF equipment rules, pp. 7–9](https://www.powerlifting.sport/fileadmin/ipf/data/rules/technical-rules/english/2026_IPF_Technical_Rulebook__effective_01_March_2026__v3.pdf) |
| Bumper plates | The 10, 15, 20 and 25 kg rings use the 450 mm nominal diameter, 50.4 mm bore and the four published thicknesses. On a 50 mm sleeve the radial clearance is 0.2 mm. Sixteen convex sectors approximate the circular rims. The 2.5 and 5 kg change plates use our own compact profiles. [Rogue Color KG Training 2.0](https://www.roguefitness.com/rogue-color-kg-training-2-0-plates-iwf) |
| Dual pulley | The base and top bound a 1.40 × 1.42 × 2.20 m machine. Two independent 75 kg stacks run through 2:1 cables. The model uses a frictionless cable and ideal guides. Outlet height, handle shape and 5 kg selector increments are local design choices. [Life Fitness OP-DAP](https://www.lifefitness.com/en-us/catalog/strength-training/cable-machines-functional-trainers/life-fitness-dual-adjustable-pulley-2-1) |
| Smith machine | Depth 1.26 m, bar width 2.197 m, top height 2.357 m. The guide is tilted 7°. The model represents the published 13.6 kg starting resistance with a lumped moving mass and includes 13 racking positions and eight storage pegs. Peg spacing, safety-stop height and guide losses are approximations. [Hammer Strength HSSM](https://www.lifefitness.com/en-gb/catalog/strength-training/benches/smith-machine) |
| Other stations | The power rack, deadlift platform, plate trees and adjustable utility bench are our own metre-scale designs. Rack and bench pad stiffness, sleeper contacts, weight distribution and motor impedance still need comparison with physical hardware. |

## Collars and stack selectors

Each training collar has a 47.625 mm axial width and a mass of 0.1928 kg. These follow the HG 2.0 specification of 1.875 inches and 0.85 lb per pair. The simulated lock uses an eccentric pressing directly on the sleeve, with a compliant pivot and an over-centre stop. Strnad describes this mechanism in figures 6 and 7 of US 5,591,109. [Rogue HG 2.0 specifications](https://www.roguefitness.com/rogue-hg-2-0-collars) · [Strnad's patent](https://patents.google.com/patent/US5591109A/en)

The housing's 52 mm open bore, the 5 mm cam radius, eccentric offset (5.5 mm tangential and 3 mm radial), 40 kN/m radial spring, cam–sleeve sliding coefficient of 0.75 and 2.40 rad lever stop are project choices. Closing the lever compresses the spring through sleeve contact. The pad maintains pressure after the fixture releases the lever. The measured retention covers one 10 kg plate on one racked 50 mm sleeve under a 60 N outward pulse for 0.22 s. The vertical fixture below measures time-dependent slip. Drop impacts, wear and cycle life are outside these tests.

Each cable tower has a stem attached to its 5 kg head plate. The 80 g pin passes through an 11.2 mm square opening in the chosen slab and a second bore in the stem. The shank diameter of 10 mm and usable length of 110 mm follow the Lifemaxx LMX60.A. The modeled rear stem face is 107 mm from the front of the plate. The stack is project-designed and uses no magnetic holding force. [Pin dimensions](https://www.lifemaxx.com/en/lmx59a-and-lmx60a-magnetic-weight-stack-pin-8-10mm.html) As the cable raises the stem, its lug lifts the pin. The pin lifts the slab and the spacers above it carry the rest of the selected stack. The model guides the pin in the insertion and vertical directions. One contact per spacer represents vertical load transfer between guided plates. The rectangular openings, 43 mm pitch, 1 N insertion-axis friction and 5 kg increments are project parameters. The OP-DAP manual specifies changing the pin with the plates down and inserting it fully. [Life Fitness OP-DAP specifications](https://www.lifefitness.com/en-us/catalog/strength-training/cable-machines-functional-trainers/life-fitness-dual-adjustable-pulley-2-1) · [Owner's manual, rev. AA, pp. 5–6 and 34](https://kb.cybexintl.com/Owners_Manuals/Strength/AI_OP_DAP_Dual_Adj_Pulley_1013248-0001_English.pdf)

The fixture draws a handle vertically downward against a virtual spring, holds it and returns the stack before moving the pin. It measures the external grip force and the tendon constraint force independently. The 0.35 kg handle supplies about 3.43 N of the downward load through gravity. The travel ratio compares the grip to the moving pulley on the head plate. The record also gives the selected slab's rise, the idle side's maximum excursion and the stack's return error. These are native MuJoCo CPU results. The default captive guide allows withdrawal and vertical travel. The free variant can also move laterally and rotate. A tension-only cord limits its separation from the head to 0.73 m. The mass, hole shape, guide friction and cord length are modeling choices. In 19 insertions the compliant fixture held orientation, applied up to 6 N per translational axis plus gravity compensation, and released before reading the selected row. The readout checks the shoulder at the slab face and the tip through the stem, allowing 1 mm of solver deflection beyond the geometric centreline clearance. Robot dexterity, cable bearing losses and cord snagging are outside that measurement. [Measurements and procedure](embodied-gym.md#collar-retention-and-selector-operation) · [Raw readings](../notes/2026-12-01-v05-equipment.json)

### Vertical collar retention

Alex at King of the Gym tested collars under 100 lb of plates on a vertical sleeve for roughly one minute. He reported continued slip for the Hex, about 1 mm of initial slip for the Olympic and about 1.5 mm for the Pro Magnet. This first-person comparison establishes a useful external load and observation time. The individual hardware, sleeve surface, preload and displacement uncertainty differ from our fixture. We used the static part of this test. [Original test and photographs](https://www.kingofthegym.com/lock-jaw-barbell-collars-review/)

The CPU fixture copies the gym's collar, lever, contact surfaces, sleeve and plate sectors. It rotates the sleeve vertically, fixes it and constrains a plate to axial translation. The plate mass is scaled to 45.359237 kg. A jig holds the collar during assembly. A 3.5 N·m torque closes the lever, then the torque is removed. The plate settles under a 2 N preload for one second before the jig releases. We check the measured support reaction and track collar migration on the fixed sleeve at 50 Hz. Gravity ramps give the desired axial weight. The loading criteria are project choices.

| Cam sliding coefficient | First load at 2 mm, 20 kN/m spring | 40 kN/m | 120 kN/m |
| ---: | ---: | ---: | ---: |
| 0.40 | 54 N | 91 N | 168 N |
| 0.75 | 76 N | 125 N | 169 N |
| 1.05 | 95 N | 125 N | 168 N |

Each cell is a fresh 50 N/s ramp. The open control crossed 2 mm at 12 N. A separate trial per cell ramps toward 444.97 N in one second and would hold it for 60 s. All nine reached 2 mm during the ramp. The default μ = 0.75 and k = 40 kN/m reproduce the racked-bar loading and return cycle. As a static cross-check, equal opposing normal loads of 131 N with μ = 0.75 at the cam and 0.20 at the housing give about 124 N of available axial friction. That is close to the 125 N ramp observation. Under the same idealized two-contact calculation a 445 N load would require about 468 N of normal force at each side. In lower sustained-load trials with this default, 5, 20 and 60 N crossed 2 mm at 41.44, 9.68 and 3.42 s from the start of the ramp. With identical materials and a separate fixture using three MuJoCo NoSlip iterations, the 60 N load held for the full 60 s with 0.061 mm peak migration. The default room uses zero NoSlip iterations. This comparison exposes numerical creep in the nominal sustained-load result. These defaults represent one light-duty simulation profile. They underestimate the reported retention of the stronger commercial collars. A single load/displacement observation does not identify friction and stiffness independently. [Measurements, hashes and reactions](../notes/2026-12-01-collar-sensitivity.json) · [Fixture](../tools/measure_collar.py)

## Weight and friction

Each simulation starts with gravity of 9.81 m/s². In MuJoCo the nominal sliding coefficients are 0.80 for a dumbbell head on the floor, 1.05 for the robot jaw pad, and 0.20 for a bar sleeve. Use a value measured for the actual pair of surfaces when available. The benchmark defaults are dry-contact assumptions. They can be changed independently on reset. Each default reset restores the original values.

```python
obs, info = env.reset(options={
    "contact_mu": {"dumbbell_floor": 0.4, "jaw_pad": 1.05, "bar_sleeve": 0.2, "collar_cam": 0.75},
    "collar_stiffness_N_per_m": 40000,
    "bench_rest_m": 0.95,
})
```

We exported the same 5 kg dumbbell with both heads and its handle and ran independent CPU solvers at a 2 ms time step. A known horizontal force applied in free space estimated mass from acceleration. A separate drop established the fall distance. On the level floor we applied a constant horizontal force along the dumbbell axis at its centre of mass. We bracketed the force producing more than 2 mm of displacement in 0.4 s. Isaac Lab used equal static and dynamic coefficients to match MuJoCo's single sliding coefficient. We bound the pair explicitly in both tests. [Raw readings and scene revision](../notes/2026-12-01-physics-backends.json)

| Measurement | MuJoCo 3.10.0 | Isaac Lab 3.0, OvPhysX CPU |
| --- | ---: | ---: |
| Mass from impulse | 5.00000 kg | 5.00004 kg |
| Free fall in 100 ms | 49.05 mm | 49.11 mm |
| Centre height at rest | 49.92 mm | 50.00 mm |
| Slip bracket at μ = 0.4 | 19.62–19.93 N | 19.62–19.93 N |
| Slip bracket at μ = 0.8 | 39.24–39.55 N | 39.24–39.55 N |

This benchmark covers a family of simulated contact conditions. The impulse test constrains total mass. It leaves rotational inertia and rubber wear unidentified. A full lift also depends on the physical robot's torque limits, tracking bandwidth and gripper hardware.

## Training actions

The primary gym strength result is the highest verified load per free-weight exercise. `EmbodiedGym-StrengthStation-v0` provides five exercise starts in the same room, actual free-weight loads, and contact evidence for form review. The first G1 policy attempts have deterministic motor replays. [Scorecard, motion rules and station protocol](strength-scorecard.md)

The native task `gymnasium.make("sports_bench:EmbodiedGym-PickupReturn-v0", mass_kg=2.5, side="left", vision=True)` starts the same G1 at the entrance. A policy commands individual joints and jaws. The evaluator identifies the named dumbbell and checks two-jaw contact, support force and its original slot. The hold requires at least 10 cm lift for one second. The shelf must carry at least 90% of weight before release, then the dumbbell must settle within 2.5 cm horizontally and 1.5 cm vertically of its slot for half a second. Fall, early release and timeout have their own outcomes. The tests cover the scoring logic and a no-motion policy. The independently motorized gripper fixture exercises actual pickup mechanics. The closed-loop policy report gives the actual referee outcomes. [Frozen policy baselines](policy-baselines.md)

| Proposed next actions | Observable completion |
| --- | --- |
| Carry two light dumbbells | Pick both from their slots, traverse a measured distance without floor contact and return each under control. |
| Load, lift and unload | Retrieve matched plates from the trees, insert them on the sleeves, verify load on both sides, complete the lift, rack the bar and return the plates. |
| Cable row | Grasp the handle, move the selected stack through a specified excursion, then return it under control. Track handle force, stack travel and foot contacts. |
| Smith machine repetition | Support and unlock the guided bar, complete the range of motion and rerack on the hooks. Check the hook contacts and transfer of load. |

## Isaac Lab import

The reference room, robot, joint control, equipment forces and task rewards run in native MuJoCo. NVIDIA's converter exported the complete room as a composed USD asset and the 5 kg dumbbell separately. Its input adapter materializes inline collision hulls as OBJ files and preserves their local coordinate frames. The single-weight test runs in an actual Isaac Lab simulation context with the OvPhysX CPU backend. In a 100 ms full-room OvPhysX step test, 112 rigid-body prims loaded. Without the MuJoCo entrance controller and translated locks, the pelvis moved 33.7 cm and the bench bar moved 4.9 cm. The importer also warned about inferred hand inertias. The full room export reports missing keyframes, explicit contact pairs, camera and light definitions and several single-joint equality locks. Cable tensions, full-body control and task scores need their own backend tests before running equivalent training in Isaac Lab. Newton/MJWarp is a separate supported Isaac Lab backend. It has not been exercised in these results. [NVIDIA's backends](https://docs.nvidia.com/isaaclab/concepts/physics-backends) · [MJCF importer](https://docs.isaacsim.omniverse.nvidia.com/latest/importer_exporter/ext_isaacsim_asset_importer_mjcf.html)

Use an isolated Linux converter environment with `mujoco-usd-converter==0.4.1`, `usd-exchange==2.2.2`, `newton-usd-schemas==0.4.0` and the benchmark dependencies. The core benchmark environment can also invoke its executable with `--converter /path/to/mujoco_usd_converter`. For Isaac Lab use a separate Python 3.12 environment with `isaaclab[ovphysx]==3.0.0`. The comparison uses CPU physics and requires the checkout's `tools/` scripts. Keep the USD root file and its Payload directory together.

```sh
uv run --frozen python -m tools.export_isaac runs/isaac/room --converter /path/to/mujoco_usd_converter
uv run --frozen python -m tools.export_isaac runs/isaac/weight --dumbbell-kg 5 --converter /path/to/mujoco_usd_converter
uv run --frozen python -m tools.compare_rigid mujoco
/path/to/isaaclab/python -m tools.compare_rigid isaaclab --usd runs/isaac/weight/gym_dumbbell.usda
/path/to/isaaclab/python -m tools.check_isaac_room runs/isaac/room/embodied_gym.usda
```

The bibliography maps each external specification and software dependency to the parameters it supports. [Reference index](references.md) · [BibTeX](references.bib)
