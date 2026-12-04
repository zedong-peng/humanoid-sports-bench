# Marine PFT results on the G1 with project twin-slide grippers

These archived sessions predate the official Dex3-1 edition. [G1 EDU replays on both Dex3-1 hands](dex3-results.md#marine-pft-appendix)

The registered test uses the general male age-30 table at low altitude. Each recorded route is a continuous single-reset session with ordinary contact dynamics and two simulated five-minute recoveries. At an unreached starting posture the tested adapter withdrew after eight seconds. The public Gymnasium entry point permits longer attempts. [Test and human references](pft-referee.md) · [Source tables](../standards/tables/usmc_pft.csv)

| Controller | Pull-ups / push-ups in their respective sessions | Plank seconds, pull-up / push-up sessions | Three miles | Original total / normalized suite |
| --- | ---: | ---: | --- | --- |
| Lucky Robots, published walker, zero walk command for stationary events | 0 / 0 | 0 / 0 | Incomplete | Unavailable / unavailable. [Pull-up session](../notes/2026-12-02-pft/lucky-pullup.json) · [Push-up session](../notes/2026-12-02-pft/lucky-pushup.json) |
| Direct PD, open-loop station posture targets | 0 / 0 | 0 / 0 | Incomplete | Unavailable / unavailable. [Pull-up session](../notes/2026-12-02-pft/pd-pullup.json) · [Push-up session](../notes/2026-12-02-pft/pd-pushup.json) |
| VIRAL, published ball-task policy and HOMIE | 0 / 0 | 0 / 0 | No qualifying 50 m run | Both routes incomplete. [Pull-up session](../notes/2026-12-02-pft/viral-pullup.json) · [Push-up session](../notes/2026-12-02-pft/viral-pushup.json) |
| GR00T N1.7 G1 Factory and HOMIE | 0 / 0 | 0 / 0 | No qualifying 50 m run | Both routes incomplete. [Pull-up session](../notes/2026-12-02-pft/groot17-pullup.json) · [Push-up session](../notes/2026-12-02-pft/groot17-pushup.json) |

For PD and Lucky, the upper-body scores tie at zero, selecting the pull-up route. Neither route has a finish time. Lucky's published walker freezes its arms in walking mode. The adapter kept both sets of native jaw targets at their initial values and supplied the prescribed standing or walking command. The starting posture alone gave direct PD no full push-up cycle. VIRAL executed 30,801 action calls through the pull-up, plank and recovery intervals. It withdrew at setup for both stationary events. At 616.02 s its short-run preflight ruled out the full run. [Selection and coverage policy](fitness-suites.md) · [VIRAL policy record](../notes/2026-12-02-pft/viral-pullup.json) · [Lucky release and weights](policy-baselines.md)

GR00T applied 30,801 motor commands in each continuous route. It withdrew at the respective upper-body and plank setups. Both sessions ran the two five-minute recoveries to completion. The running preflight gave a best upright one-second forward speed of 0.14126 m/s. Both routes ended at 616.02 s without a three-mile finish time. [Pull-up route and action digest](../notes/2026-12-02-pft/groot17-pullup.json) · [Push-up route and action digest](../notes/2026-12-02-pft/groot17-pushup.json) · [Measured short run](../notes/2026-12-02-pft/run-groot17.json)

VIRAL and GR00T also tied at zero upper-body points, selecting their incomplete pull-up routes. Each pair spans a refactor of the unstarted three-mile course in commit `d570312`. The upper-body and plank rules and scoring tables match. Each controller used its own preflight for both routes and stopped before starting the course. Each record retains its own referee hash. [Paired route card](../notes/2026-12-02-pft/routes.json) · [Both versions and selection rule](../tools/pft_route_scorecard.py)

## Short running diagnostic

The frozen VIRAL and GR00T N1.7 adapters also completed the same 20-second CPU preflight. Neither crossed the start line. Their best trailing one-second forward speeds were 0.00503 and 0.14126 m/s respectively. Best five-second speeds were 0.00124 and 0.03746 m/s. [VIRAL trace](../notes/2026-12-02-pft/run-viral.json) · [GR00T trace](../notes/2026-12-02-pft/run-groot17.json)

The course extends along the native level plane outside the gym. Short runs used a standing start 0.18 m behind the surveyed gate, a 50 m target and a 20 s cap. Best one- and five-second speeds use signed forward pelvis displacement in full upright windows. A controller must average at least 2.874 m/s from the signal over a completed 50 m trial before launching a full three-mile dynamics attempt. A synthetic continuous 4,828.032 m out-and-back crossed both surveyed gates in the independent course test. [Timing and missed-turn tests](../tests/test_pft.py)

| Controller | Start-line crossing | Best 1 s speed | Best 5 s speed | End |
| --- | ---: | ---: | ---: | --- |
| Lucky original | 1.007 s | 0.301 m/s | Insufficient upright time | Fell at 1.38 s. [Trace](../notes/2026-12-02-pft/run-lucky.json) |
| Lucky gain-matched, separate diagnostic | Unreached | 0.113 m/s | 0.016 m/s | Upright at 20 s. [Trace](../notes/2026-12-02-pft/run-lucky-gains.json) |
| Direct PD | Unreached | 0.001 m/s | 0.00019 m/s | Upright at 20 s. [Trace](../notes/2026-12-02-pft/run-pd.json) |

## Feasibility and referee acceptance

| Station or check | Evidence obtained on CPU | Remaining gap |
| --- | --- | --- |
| Forearm plank | The 33.417 kg free-root G1 held the legal six-contact posture for 225.0 s. A joint-space script drove the unchanged, effort-limited motors. The referee sampled every 5 ms and table 2-4 awarded 100. | This is a single-station feasibility witness. [Contact samples, hashes and score cell](../notes/2026-12-02-pft/witness-plank-feedback.json) |
| Push-ups | A scripted cycle produced three complete, counted repetitions before a support fault at 11.62 s. The signed left-foot clearance at the first fault was 0.0034 mm. Both hands and the other foot still touched the floor. | The male 26–30 minimum is 39. Comparison with independent video adjudication and sensitivity to numerical contact thresholds are outstanding. [Physical trace](../notes/2026-12-02-pft/witness-pushup-cycle.json) |
| Pull-ups | In the legal preparation pose the feet cleared the floor by 0.706 m. Both hands contacted the existing 32 mm rack bar. A separate 44.45 mm fixed bar also fitted the hands. The observed continuous four-jaw support with no other contact lasted 0.030 s and 0.040 s, respectively. | Neither setup reached a stable dead hang or a valid rep under the native 28 N per-jaw limits. The held-out profile needs five reps for 40 points. [Rack](../notes/2026-12-02-pft/witness-rack.json) · [Freestanding bar](../notes/2026-12-02-pft/witness-freestanding.json) |
| Three miles | The course referee recognized the full surveyed path and rejected early turns. The physical short-run outcomes are above. | A continuous full-distance dynamics witness is open. [Course referee](../sports_bench/referees/pft.py) |
| LLM translation | Frozen Qwen2.5-0.5B-Instruct selected executable rule fragments for eight fields from the original Marine pages on CPU. Twenty-five labelled traces were withheld from the model. Eighteen agreed, including the first-ten retest and the lifted-hand plank stop. | Three binary false accepts, one false reject and three numeric mismatches caused rejection. The candidate counted a chin crossing without the return, accepted a shallow push-up and added both upper-body scores. The ranked runs use the separately implemented referee. The corpus has engineering-authored labels. Independent human review of robot video remains open. [Program and checkpoint](../standards/synthesis/qwen-program.json) · [All 25 verdicts](../standards/synthesis/qwen-audit.json) |

The numeric table transcription passed a separate check of 562 out of 5,208 printed cells, stratified across exercise, sex and age group. All 39 tests passed with MuJoCo 3.10.0 and the project’s locked environment on the CPU host. [Cell audit](../standards/audits/usmc-pft.json) · [Holdout inputs](../standards/synthesis/pft-holdout.json)

## Reproduction

For twin-slide dynamics, use the historical gym at commit `5bdd654` with its locked environment and the selected controller's CPU packages. The archived records identify the exact scorer and adapter revision for each route. The Qwen worker uses a local Transformers/PyTorch environment, its pinned checkpoint and Poppler's pdftotext. The current checkout runs the calibrated Dex3-1 preparations. [Twin-slide gym revision](https://github.com/zedong-peng/humanoid-sports-bench/tree/5bdd654b80bb4f1fffe6f83ee3f320125bd82291) · [Dex3-1 preparation audit and station results](dex3-results.md#calibrated-station-starts)

```sh
python -m tools.pft_run_probe --policy pd --output runs/pft/run-pd.json
python -m tools.evaluate_pft --policy pd --upper pullup --output runs/pft/pd-pullup.json
python -m tools.evaluate_pft --policy pd --upper pushup --output runs/pft/pd-pushup.json
python -m tools.evaluate_pft --witness plank --seconds 226 --output runs/pft/witness-plank-feedback.json
python -m tools.pft_pushup_witness --output runs/pft/witness-pushup-cycle.json
python -m tools.synthesize_pft --checkpoint runs/qwen-pft --output runs/pft/qwen-program.json
python -m tools.synthesize_pft --audit runs/pft/qwen-program.json --output runs/pft/qwen-audit.json
```

To recompute the historical paired scores from the archived terminal records, use the current checkout and run `python -m tools.pft_route_scorecard notes/2026-12-02-pft --output runs/pft/routes.json`. [Paired route selection](../tools/pft_route_scorecard.py)
