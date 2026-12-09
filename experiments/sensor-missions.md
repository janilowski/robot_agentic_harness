# Sensor evidence and lab missions

GPT-6 Luna ran with up to 16 decisions, eight camera images and 48,000 cumulative input tokens per mission. The revised system instructions prohibit estimating physical quantities by eye. For a measurement they require the instrument, acquisition time, sector or image cell where applicable, value and unit. RGB supports visual identification. An unsupported quantity must be marked unverified. [Planner instructions](../planner.py)

## Full benchmark

Both prompt variants ran once on the same 19 task/seed pairs. University missions and recall used seeds 1–3. Approach and survey reused the two layouts per task from the original pilot. The only change between the two variants was the instruction to cite the readings needed for the mission, keep the final report brief and end with the fields the mission requests. All trials retained the same model, tools, scoring thresholds and budgets. The concise variant is now the default.

| Trial | Require sensor citations | Also keep the report concise |
| --- | ---: | ---: |
| Recall the initial colour after seven actions | 1/3 | 3/3 |
| Count cylinders in the room | 0/2 | 2/2 |
| Approach the red object and identify its shape | 0/2 | 0/2 |
| Inspect the folded quadruped | 0/3 | 0/3 |
| Patrol two landmarks and return | 0/3 | 0/3 |
| Measure the change in forward clearance | 0/3 | 1/3 |
| Photograph the case with parallax | 0/3 | 0/3 |
| **Total** | **1/19** | **6/19** |

Seven of the 17 completed reports with the first prompt reached the 600-character limit. Two further runs ended with an incomplete model response, both in parallax. In two recall trials Luna named the correct initial colour in the narrative and used all seven intervening actions, but the report ended before the required colour field. With the concise prompt, all 19 runs produced a final report and one reached the character limit. These paired trials reuse one lab layout, vary sensor noise, and sample the model once per condition. They do not measure performance across different labs. [All 41 run records, model instructions and tool calls](sensor-missions.jsonl)

## New missions

| Trial | Independent check | Reference run |
| --- | --- | --- |
| `clearance` | Read the forward LiDAR sector at two stops. Travel ≥0.50 m forward within 10° of the first heading, reduce the range by ≥0.30 m and report both readings and their difference to the nearest centimetre. | On seeds 1–3, a two-second forward command at 0.5 m/s moved the base 0.80–0.82 m. LiDAR clearance decreased by 0.41, 0.41 and 0.46 m. |
| `parallax` | Photograph the upright checkerboard case from two positions ≥0.75 m apart with ≥20° between the sightlines from the case. Each exposure must show the case at the benchmark's normal visibility threshold. | On seeds 1–3, turning 65°, walking and turning back 110° gave 1.315–1.325 m between stations and 25.52–25.66° of parallax. The case was visible in both photos on all three seeds. |

The clearance scorer compares the report to the measured sector values and checks the motion against the private pose trace. The parallax scorer uses the base position at the exact exposure time. A repeated frame, an in-place turn or straight travel toward the case cannot produce a passing pair. [Clearance reference](../tests/test_clearance.py) · [Parallax reference](../tests/test_parallax.py)

With the final prompt all three clearance reports contained the correct two LiDAR readings, acquisition times and difference on manual inspection. Two runs met the physical conditions, two produced the required final fields, and one met both. Seed 2 travelled 0.60 m and correctly reported 2.23 m minus 1.79 m as 0.44 m. It omitted the required fields. The scorer records matching labelled measurements, suffix format and physical progress separately. All six clearance action sequences were replayed against the final scorer, with identical tool readings and unchanged pass/fail results.

Two parallax runs reached the required separation (0.784 and 1.198 m); their best angles were only 0.09° and 12.43°. On patrol, seed 3 inspected the first station. On inspection, two runs photographed the robot and none took a qualifying close view. The heading readout also merits a separate test. In the first parallax run with the initial citation prompt, Luna interpreted −0.2° relative to the starting heading as the angle of the last turn. The gyroscope measured +87.6° for that turn.

## Inspection prompt comparison

All rows used the corrected LiDAR and the 512 × 288 camera. All three seeds start in the same room and pose with different sensor noise. Each row contains one live decision sequence per seed. The visibility column counts runs with a frame showing at least 800 target pixels.

| Prompt | Passed | False success claims | Target visible | Walk commands |
| --- | ---: | ---: | ---: | ---: |
| Previous instructions | 0/3 | 0/3 | 0/3 | 0 |
| Require sensor citations | 0/3 | 0/3 | 0/3 | 0 |
| Also prompt a change of viewpoint | 0/3 | 1/3 | 2/3 | 2 |

The exploratory variant added just this text to the sensor instructions.

> When searching, a second read at the same sensor timestamp repeats the same data. If a view is inconclusive, turn towards an unexamined heading using the gyroscope, or use LiDAR to choose a clear direction and walk to another viewpoint before looking again.

On seed 3 that variant saw the robot on its carton. It correctly cited 1.12 m and 1.01 m from two stereo cells at 16.0 s and explicitly said that its horizontal range to the target centre was unverified. It nevertheless set `success=true`. The simulator measured 1.75 m. Under the sensor-only change, all three final inspection reports quoted genuine readings, but two gave the time of the body-state packet for their stereo measurements instead of the camera acquisition time. The exploration hint remains an experimental variant. [Previous trials](university-inspection.jsonl)

The 38 full-benchmark runs and three exploration comparisons used 735,954 input and 41,092 output tokens. Estimated cost at standard Luna rates before cache adjustments was **$0.0941**. [Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)
