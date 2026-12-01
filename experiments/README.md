# Paired Go2 pilot

Both models counted the cylinders correctly in both rooms. In four approach runs, both identified the red object’s shape correctly, and Sol finished within one metre once. Neither model claimed a successful approach.

Four random seeds were drawn before the runs. Both models received the same mission, layout, initial heading and sensor noise seed within each pair. The planner used onboard observations and had up to 16 decisions, including its final report. The evaluator checked the private scene and body trajectory after each run. All eight runs finished upright without a runtime error. [Trial records and action logs](pilot.jsonl)

![Onboard view of a purple sphere and a red box against a wall](first-view.jpg)

Left onboard camera at 1.0 s in the first approach room. The pilot retained the stereo summaries. This image comes from a replay with the same seed, timestamp, depth sectors and valid-pixel fraction.

| Task and seed | Model | Independently measured result | Claimed success | Scored pass | Decisions |
|---|---|---|---|---|---:|
| Approach · 6553978167579543523 | Luna | Box correct, 1.040 m from centre | No | No | 14 |
| Approach · 6553978167579543523 | Sol | Box correct, **0.847 m** | No | No | 11 |
| Survey · 6286079021904389976 | Sol | 2 reported / 2 cylinders | Yes | Yes | 14 |
| Survey · 6286079021904389976 | Luna | 2 / 2 | Yes | Yes | 10 |
| Approach · 2847455046831198256 | Luna | Box correct, 2.301 m | No | No | 16 |
| Approach · 2847455046831198256 | Sol | Box correct, 1.097 m | No | No | 16 |
| Survey · 8875863000171897018 | Sol | 1 / 1 | No | No | 14 |
| Survey · 8875863000171897018 | Luna | 1 / 1 | Yes | Yes | 10 |

A scored pass required an upright robot, a correct answer and a positive completion claim. An approach also required the robot to **finish** within 1.0 m of the red object’s centre. Luna met the objective in 2/4 runs and scored 2/4. Sol met the objective in 3/4 and scored 1/4. At 0.847 m, Sol reported that a forward LiDAR return could not establish centre distance. On the second survey it gave the correct count but flagged a partly visible object. Both models used all 16 decisions on the second approach.

Each task had two layouts and one run per model per layout. Both sampled red approach objects happened to be boxes. The pilot leaves approach identification for other shapes and repeatability across independent model responses untested. This command reruns the second Luna survey with its original seed.

```bash
OPENAI_MODEL=gpt-6-luna uv run --locked --env-file .env demo.py --headless --trial survey --seed 8875863000171897018 --report survey.json
```

## API usage

| Runs | Generations | Input tokens | Output tokens | Estimated USD |
|---|---:|---:|---:|---:|
| Luna, four paired trials | 50 | 80,008 | 2,867 | 0.0094343 |
| Sol, four paired trials | 55 | 86,720 | 1,765 | 0.1910900 |
| Luna, separate unscored camera check | 2 | 1,577 | 83 | 0.0001992 |

The paired pilot used an estimated **$0.2005243**, or **$0.2007235** including the camera check. Each generation also had one input-count request. Estimates apply standard input/output rates to the SDK token totals, before any cache adjustments. The run log contains no invoice data. The runner reserved $0.20 per Sol run and $0.01 per Luna run, allowing for a 1.25× input cache-write rate and 10% margin, for a combined $0.85 allowance. [Sol model pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Luna model pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)
