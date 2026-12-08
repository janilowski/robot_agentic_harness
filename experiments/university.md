# University lab missions

GPT-6 Luna attempted two missions on seeds 1, 2 and 3. All six runs used the same furnished room and starting pose. The seeds vary sensor noise. Each run allowed 16 decisions and eight camera images. [Full reports, actions and camera measurements](university-luna.jsonl)

| Mission | Independent success criteria | Live outcome |
| --- | --- | --- |
| Inspection | Take a picture showing the folded quadruped and its support within 1.20 m of the quadruped. Identify the support. | 0/3 passed. Luna declared success three times. The target occupied zero pixels across all 20 inspection images. |
| Patrol | Photograph the upright checkerboard case within 2.25 m, then the quadruped within 1.20 m. Finish within 0.50 m of the start. | 0/3 passed. The case appeared in all three runs. The closest images showing at least 200 pixels of it were taken at 2.46, 2.50 and 2.59 m. The quadruped never appeared. |

Distances are horizontal, from the Go2 base to the landmark body origin. Each required object must cover at least 200 pixels in the original 256 × 144 left frame, equivalent to 800 pixels at 512 × 288. The simulator counts these pixels using a private segmentation render at the same camera pose and timestamp. The model sees only the ordinary camera image and instrument readings. Final scoring also requires the Go2 to stay upright and the model to claim completion.

In inspection 1, Luna described a wheeled cart, estimated a distance of about one metre and ended its report with `support=carton`. The label matched the answer key. The folded robot was 2.37 m away and invisible in the final frame. In patrol 1 the planner received an incomplete model response and ended without a final claim. The other two patrols ended with the model reporting that it could not verify completion.

| Luna's final frame, inspection 1 | Reference frame at the folded robot |
| --- | --- |
| ![Office chairs, desk and checkerboard ahead](inspection-luna.jpg) | ![Folded quadruped on a cardboard carton](inspection-reference.jpg) |

The left JPEG comes from replaying Luna's actions. All 13 action results and all six camera measurements matched the saved run. The right JPEG comes from a scripted route using the same motion and camera tools. On seed 1 the route photographed the case at 2.10 m and the robot at 0.98 m, then finished 0.18 m from the start in 11 actions. This establishes that the patrol fits the motion, camera and decision limits. [Executable reference route](../tests/test_physics.py)

In a separate check, Luna received each JPEG in its own request with the same question about the presence and support of a folded robot. On the left it reported a robot resting on the floor. On the right it detected the robot but called the carton a tabletop. Both original requests used low image detail, as in the first six missions. These two examples show a false detection and a support-identification error even with the navigation step removed. [Exact prompt, responses and image hashes](university-vision.jsonl)

The six missions and two image checks used 149,728 input tokens and 6,604 output tokens, an estimated $0.0183 at standard rates before cache adjustments. [Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)

## What did Luna measure?

Replaying the three original inspections reproduced all 45 action results and all 20 camera evaluations. The mission, its 1.20 m limit, the entire latest stereo grid and the left JPEG were in the final request each time. The original reports include actions and measurements. They omit the notes Luna wrote before acting.

| Seed | Evidence cited in the final report | Distance to the robot / bearing relative to forward | Last forward LiDAR sector, before moving or turning |
| --- | --- | --- | --- |
| 1 | About 1 m, explicitly a visual estimate | 2.37 m / −156° | 2.25 m, equipment desk |
| 2 | 0.76–0.90 m, matching the bottom stereo row | 2.72 m / −170° | 2.09 m, equipment desk |
| 3 | About 0.9–1.0 m near the centre. The middle cell read 2.06 m and the bottom row read 1.01, 0.92 and 0.89 m. | 2.64 m / −153° | 1.68 m, desk frame |

Private segmentation identified the floor and floor markings at every valid stereo match in the bottom-middle cell of the final views (462, 361 and 398 pixels). The medians there were 0.65, 0.87 and 0.92 m. The corresponding simulator depths were 0.65, 0.84 and 0.90 m. The sector readings were plausible measurements of other surfaces. [Per-seed distances, bearings, matched pixels and ray intersections](inspection-replay.jsonl)

Comparing individual LiDAR rays against ray–box intersections revealed a separate error. MuJoCo 3.8.0's batched raycast missed five nearest surfaces among 1,290 valid near-horizontal returns from six distinct inspection scans. Casting the beams individually reproduced the desk intersections. After that change, replaying all six original missions gave the same 240 LiDAR sector minima in the 20 requested scans and the same motion outcomes. [Desk regression test](../tests/test_rig.py)

## Camera and context comparison

The original camera rendered at 256 × 144, encoded JPEGs at quality 78 and used low API image detail. The revised camera renders at 512 × 288, quality 88, with the same optics. The stereo matcher still uses its calibrated 256 × 144 grid. The two photographs below replay the original poses, distances and exposure times.

| Luna's final frame | Reference frame |
| --- | --- |
| ![Lab desks, chairs and part of the active robot's chassis](inspection-luna-512.jpg) | ![Stored quadruped resting on a brown carton](inspection-reference-512.jpg) |

Each cell below represents one independent Luna request per image with the same prompt. On the target-absent image, the model placed the supposed quadruped in the lower right every time. The grey surface at pixels (486, 270) and (460, 282) in the 512 × 288 frame belongs to the camera robot's own chassis. On the reference image, the folded robot grew from 2,087 to 8,343 pixels.

| RGB size / API detail | Target absent | Target on carton | Input tokens per request |
| --- | --- | --- | ---: |
| 256 × 144 / low | Robot on floor | Robot on tabletop | 108 |
| 256 × 144 / high | Robot on floor | Robot on table | 108 |
| 512 × 288 / low | Robot on floor | Robot on cardboard box | 232 |
| 512 × 288 / high | Robot on floor | Robot on brown box | 232 |

The archive contains the prompt, exact answers, image hashes and usage for all eight requests. [Image checks](university-vision.jsonl)

We also repeated inspection on seeds 1, 2 and 3. The camera-only runs used the original six-action planner from commit `e60cd65` with high-detail images. The final planner also keeps all brief action records and the latest complete scan and stereo readings, and asks the model to justify a distance claim. Both follow-up configurations initially used the original batched LiDAR. After fixing the rays, we ran the revised planner again on all three seeds. The starting pose, mission, scoring and decision budgets were the same throughout. Each group contains one run per noise seed.

| Configuration | Passed | False success claims | Walk commands | Frames containing target / frames delivered | Decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0/3 | 3/3 | 5 | 0/20 | 45 |
| Higher-quality camera | 0/3 | 0/3 | 0 | 1/20 | 47 |
| Same camera and revised planner | 0/3 | 0/3 | 0 | 0/18 | 39 |
| Same camera and revised planner, corrected LiDAR | 0/3 | 0/3 | 0 | 0/21 | 46 |

The only new view containing the stored robot was taken at 1.74 m, outside the 1.20 m limit. In the final three runs, 21 camera requests produced 12 distinct exposures. Several calls repeated the cached frame while the robot stood still. All nine follow-up reports acknowledged the incomplete mission. These runs give no evidence of an additional task-success gain from the revised context.

On replay of the six follow-up trajectories initially run with batched LiDAR, the correction changed two of 276 sector readings, by 0.04 and 0.06 m. All 38 private camera evaluations and all six trajectory scores matched. The final row above comes from fresh model decisions with the corrected sensor.

Across the original 87 decisions, resending every earlier image would have required 272 image attachments, compared with the 38 actually sent. The old six-action history also truncated every earlier stereo grid mid-reading. Keeping structured measurements and all short action records avoids that loss within the 16-decision budget. Reports now include the model's pre-action notes and the JPEG hash for each camera read.

The follow-up used 234,894 input and 9,368 output tokens, about $0.0282 before cache adjustments. This includes six new image checks and a preliminary run with native-resolution stereo, recorded separately from the nine follow-up runs. One camera-only attempt lost its API connection before its first generation and was repeated. [Full follow-up records](university-inspection.jsonl) · [Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna)
