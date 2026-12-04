# Embodied Gym

One G1 starts outside the south doorway of a 14 × 10 m strength room. The robot stands on its own feet and sees the equipment through its head camera. The entrance and nine station approaches share one simulation. Clearance tests cover the routes between them. All masses are in kilograms and lengths are in metres.

![The room from the entrance](gym/aisle.jpg)

## Equipment

| Station | Physical model |
| --- | --- |
| Dumbbell rack | Ten matched pairs of hex dumbbells, 2.5 to 25 kg in 2.5 kg increments. The lighter five pairs occupy the upper shelf. A 28 mm grip joins the two weighted heads. The heads rest on rails and carry weight labels. |
| Bench press | A fixed flat bench, paired J-cups adjustable between 0.75 and 1.10 m and a pair of spotter arms. The free 20 kg bar is 2.20 m long with a 28 mm shaft and 50 mm sleeves. |
| Plate storage | Two trees hold pairs of 2.5, 5, 10, 15, 20 and 25 kg plates. Each bore clears a sleeve by 0.20 mm per side. Two loose lever collars hang on the top horns of the west tree. Slide a collar up to the loaded plate and turn its lever to clamp the sleeve. |
| Dual adjustable pulley | Each D-handle has its own cable, captive selector pin and fifteen 5 kg plates. Pull the pin forward, move it to a new row and push it home. Two cable segments support the head plate. The outlet heights span 0.40–1.95 m. |
| Smith machine | A 13.6 kg moving assembly travels on 7° guides. Rotating the bar clears or engages physical hooks at thirteen levels, 0.15 m apart. Two stops catch the unlocked carriage at the bottom. The sleeves take loose plates. |
| Power rack and platform | A separate free 20 kg squat bar, spotters and a 2.18 m pull-up bar occupy the southeast corner. A third free 20 kg bar rests on low blocks on the southwest lifting platform. |
| Adjustable bench | A movable bench with a backrest adjustable from 0° to 75°. The seat, backrest and feet have collision geometry. |

![Upper left dumbbell rack, upper right bench press and plate tree, lower left dual adjustable pulley, lower right Smith machine](gym/equipment.jpg)

The room uses commercial reference values for pulley ratio, stack capacity, Smith guide angle and starting resistance. The layout and individual pieces are authored at human scale. Each gym and its machines will need measured dimensions, friction, handle force versus travel and hardware gripper characteristics for a transfer study. [Life Fitness pulley specifications](https://www.lifefitness.com/en-us/catalog/strength-training/cable-machines-functional-trainers/life-fitness-dual-adjustable-pulley-2-1) · [Hammer Strength Smith specifications](https://www.lifefitness.com/en-gb/catalog/strength-training/benches/smith-machine)

## Training interface

```python
import gymnasium as gym

env = gym.make("sports_bench:EmbodiedGym-v0", vision=True)
try:
    obs, info = env.reset(seed=0, options={
        "stack_kg": {"left": 20, "right": 40},
        "pulley_height_m": {"left": 1.30, "right": 1.45},
        "bench_angle_deg": 30,
    })
    obs, reward, terminated, truncated, info = env.step(obs["target"])
finally:
    env.close()
```

The gym policy receives joint positions and velocities, previous targets, gravity direction and base angular velocity. Enabling vision adds a 160 × 120 head-camera image. Actions specify 29 body angles and fourteen Dex3-1 finger angles in radians, ordered as `info["joint_names"]`. The two hands have mirrored joint ranges. Each thumb-abduction motor is limited to 2.45 N·m and each remaining finger motor to 1.40 N·m. [Hand assembly and calibration](g1-official-hands.md) Physics runs at 1 kHz. One environment step advances 20 ms. The room has zero task reward and a configurable episode length, defaulting to 180 simulated seconds. A task wrapper can score individual lifts, equipment preparation or a full visit.

The reset option `stack_kg` places each selector pin in its starting row. During a lift, the stem bears on the pin, the pin lifts that row, and contacts between plates lift the rows above it. Lower the stack before changing rows. `info["stack_kg"]` reports the fully seated selection on each side and returns `None` for a withdrawn or misaligned pin. The cable always lifts its 5 kg head plate. The packaged room uses a two-axis selector guide. Pass `selector_guidance="free"` to `gym.make` to use a loose, tethered pin on both stacks. Both variants use contacts between the pin, slab and lifting stem to carry the selected mass. Outlet height and bench angle are reset settings.

The loose collars are named `collar_left` and `collar_right` for their home pegs. Each has an open bore and a hinged tab. With the lever open, slide the collar onto the sleeve behind the plate. Turn the tab to the closed stop (2.40 rad), then release it. The cam presses against the sleeve. To unload, open the tab, slide the collar clear, then remove the plate. The native scene and registered environment both use the same passive mechanisms.

For native MuJoCo, load `sports_bench/data/gym.xml` with `MjModel.from_xml_path`, construct `MjData`, call `mj_resetDataKeyframe(model, data, model.key("entrance").id)` and then `mj_forward`. Keep `g1_meshes/`, `dex3/meshes/` and `gym_art/` beside the XML. The Gymnasium entry point applies this entrance pose automatically. The MJCF generator reads the packaged park robot and rebuilds the independent gym asset with `uv run python -m sports_bench.gym.build`.

## Mechanical checks

The following checks were recorded on the version 0.3 scene. The first test uses the gym robot's simulated gripper on a test carriage. The other fixtures manipulate the plates, a cable handle or the Smith bar. [Measurement program](../tools/measure_gym.py) · [Version 0.3 results and scene hash](../notes/2026-12-01-v03-gym-mechanics.json)

| Operation | Observed in MuJoCo |
| --- | --- |
| Pick up and return a 5 kg dumbbell | The two jaws lifted the dumbbell 20.2 cm and moved it 31.0 cm toward the aisle. The rails carried 0 N while it was held. After release they carried 49.05 N and the weight rested within 0.40 mm of its starting position. |
| Load the bench bar and unload it | A fixture aligned two 10 kg plates just beyond the ends of the sleeves. It slid them on and released them completely, then supported and withdrew them. Combined J-cup support measured 195.8 N empty, 392.6 N loaded and 195.2 N after removal. |
| Pull the left and right handles separately | With 20 kg selected on the left, the handle moved 38.8 cm, the selected plates rose 19.4 cm and tension reached 98.2 N. With 40 kg selected on the right, the readings were 37.6 cm, 18.8 cm and 196.2 N. The opposite stack moved less than 0.02 mm. |
| Unlock, lower, rerack and drop the Smith bar | The unlocked assembly followed a 7° guide. The hooks supported it one peg lower after release. With the hooks rotated clear, the bottom stops caught the carriage and supported 133.4 N at rest. |
| Enter the room and approach equipment | A 0.60 m wide, 1.61 m tall upright clearance envelope swept a collision-free route from the doorway to each of nine work positions. A separate four-second motor test kept the free-standing G1 upright at the entrance. |

In version 0.2, grip placement and lift speed mattered in the dumbbell check. A shallower approach with a 0.65 s lift lost the 5 kg weight. Moving the wrist 17 mm deeper and taking 1.35 s for the lift produced the result above with the same 28 N jaw limits. The two changes were tested together.

### Collar retention and selector operation

Both fixtures run `gymnasium.make("sports_bench:EmbodiedGym-v0")` on CPU. A compliant grip takes a 10 kg plate and a collar from the west tree and threads them onto the left sleeve of the racked bench bar. For each lever position the fixture releases both parts and pushes only the plate outward, along the moving bar axis, at 60 N for 0.22 s. The measurements below are outward displacements relative to the bar.

| Lever position | Plate displacement | Collar displacement | Mean normal force at cam–sleeve contact |
| --- | ---: | ---: | ---: |
| Open | 93.28 mm | 93.17 mm | 0 N |
| Locked, lever released | 0.54 mm | 0.16 mm | 131.2 N |

After opening the locked lever, the fixture pulled the collar and plate completely off the sleeve. Their closest collision surfaces cleared the sleeve by 85.5 and 93.3 mm, respectively. Back on the tree, the collar and plate rested within 0.24 and 0.86 mm of their starting centres. Their pegs carried 1.89 and 97.3 N.

The cable fixture starts one 21.6 s episode with 20 kg selected on the left and 30 kg on the right. After the first pull and return, it withdraws the left pin 130 mm, moves down four rows, seats the pin at 40 kg, and repeats the pull. It then pulls the opposite handle. Handle force is the downward force applied to the grip, averaged over the last 0.4 s of the hold. The following travel measurements use the head plate that carries the moving pulley.

| Pull in episode order | Handle force | Cable tension | Handle travel | Head rise | Travel ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left, 20 kg | 95.2 N | 98.6 N | 54.14 cm | 27.09 cm | 1.999 |
| Left, 40 kg | 193.3 N | 196.9 N | 37.78 cm | 18.90 cm | 1.999 |
| Right, 30 kg | 144.3 N | 147.6 N | 45.95 cm | 22.99 cm | 1.999 |

During each pull, the idle handle and every slab on its side moved less than 0.001 mm at the 50 Hz samples. The bottom selected row rose 1.26–1.32 mm less than the head as the pin took up clearance. The G1 received a constant entrance-pose motor target throughout these equipment trials. [Fixture code](../tools/measure_equipment.py) · [CPU measurements and scene hash](../notes/2026-12-01-v05-equipment.json) · [Parameter sources and model limits](physics-and-backends.md#collars-and-stack-selectors)

```sh
uv run --frozen python -m unittest discover -s tests
uv run --frozen python -m tools.measure_gym
uv run --frozen python -m tools.measure_equipment
uv run --frozen python -m tools.measure_collar
uv run --frozen python -m tools.measure_pin
```

The free-pin variant uses a 10 mm shank with 110 mm usable length. With a force-limited grip the 20 → 40 kg change succeeded in the centre trial and at single-axis offsets of ±0.5 mm in height or width, or ±0.25° in pitch. Offsets of ±1 and ±2 mm, or pitches of ±1° and ±3°, blocked entry. These are separate deterministic insertions with the stack at rest. The centred insertion survived release and a 193.3 N handle pull. [19 insertion trials](../notes/2026-12-01-free-selector.json)

The default cam collar crosses 2 mm of downward migration at 125 N in the vertical 50 N/s ramp. Its open control crosses at 12 N. A 60 N vertical load crosses that limit in 3.42 s including the loading ramp. [Test setup, nine parameter combinations and physical reference](physics-and-backends.md#vertical-collar-retention)

Version 0.5.0 passed 29 CPU regression tests. A wheel installed outside the checkout loaded both selector variants, returned the head image and 33 motor targets, and reproduced the packaged native scene byte for byte.

The version 0.4.0 wheel passed all 28 tests on CPU in a fresh Python 3.11 environment outside the checkout, with dependencies installed offline from the lockfile. The suite also pulled the right cable at both end rows, 75 kg and 5 kg, with a pin change between pulls. Rebuilding the MJCF produced a byte-for-byte match with the packaged scene. The run record identifies the scene and the measurement script by SHA-256.

A clean checkout of `6e5fc70` passed all 21 tests with the package installed from a wheel using the frozen lockfile. From outside the checkout the installed environment returned all 33 targets and a head image, rendered an overview, and saved a 1280 × 800 bench view. The macOS native viewer also opened the aisle camera and advanced the simulation.

Version 0.3 includes the scored task `EmbodiedGym-PickupReturn-v0`. It begins at the entrance and checks a one-second hold and a controlled return to the original slot. A fresh checkout of `6994241` passed all 25 tests. A separate, non-editable wheel installation loaded the registered task outside the checkout, produced the head-camera observation and reached timeout under a hold-pose policy. Frozen G1 policies have since been run against the full entrance-to-rack referee. [Closed-loop policy results](policy-baselines.md) [Task criteria, physical dimensions and backend tests](physics-and-backends.md)
