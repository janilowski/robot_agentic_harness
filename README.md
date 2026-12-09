# Sensor-grounded Go2 missions

A multimodal model operates a simulated Unitree Go2 through its onboard instruments. It chooses when to look, scan, walk, turn, stop or finish. MuJoCo simulates the leg motors, floor contacts and room. The default arena randomizes the layout, initial heading and sensor noise. The university scene reproduces a fixed robotics lab.

## Run on Apple Silicon or Fedora x86-64

Install `uv` and use native arm64 Python on macOS 14 or later. MuJoCo uses Apple's graphics stack and launches the interactive viewer through its bundled `mjpython`. On Fedora x86-64, install `uv`, Bubblewrap (`bwrap`) and Mesa software EGL, and enable user namespaces. The interactive viewer needs a desktop session.

```bash
uv sync --locked --python 3.12
uv run --locked demo.py --offline
uv run --locked --env-file .env demo.py "Explore the room and describe what you can see."
OPENAI_MODEL=gpt-6-luna uv run --locked --env-file .env demo.py --headless --trial survey --report trial.json
```

Set `OPENAI_API_KEY` in your shell or in the ignored `.env` file. The default model is `gpt-6-luna`. Set `OPENAI_MODEL` in the same file or your shell to override it. Use `--offline` for a deterministic, sensor-reactive instrument check without a language model (default seed 42). Add `--headless` to skip the spectator window. A saved report records the seed, actions, sensor readings, camera JPEG hashes, model-written notes, token usage and independent score where available. Pass its integer `--seed` to replay the layout. Live model decisions can vary.

The paired live pilot used four held-out rooms. Both models gave the correct cylinder count in both survey rooms. Only one of the four approaches ended within the requested metre. [Pilot results and action records](experiments/README.md)

### Benchmark history

The CLI saves each scored run, including failed attempts, as a separate JSON file under `experiments/history/`. Use `--history-dir PATH` to choose another directory. `--report` still writes an optional additional copy. Each history record includes the start time in UTC, trial, scene, seed, model or offline mode, Git commit when available, and a SHA-256 digest of the local source, dependency lock and simulation assets. The digest distinguishes uncommitted versions at the same commit.

Compare successive attempts for the same trial, seed and model (use `--mode offline` for the reactive sensor check):

```bash
python benchmark_history.py parallax --seed 2 --mode gpt-6-luna
```

In the tab-separated output, `value` is the recorded measurement and `deviation` is the difference from the nominal goal. Positive means the goal was missed. For an exact count it is the absolute error. `excess` is the amount outside the allowed tolerance. For example, a 13° heading change with a 10° maximum and 2° tolerance records a 3° deviation, a 1° excess and the reason `outside_limit.heading`. A missing measurement is stored as `null`. `change_in_deviation` compares with the previous available measurement for the same scene, criterion, unit, direction, goal and tolerance. Negative change means closer to satisfying the requirement or further inside it.

The JSON retains the exposure times used for photo measurements. For parallax, the recorded angle and baseline come from the same pair. Among pairs with the same grade, the scorer picks the one with the smallest worst deviation relative to its tolerance. Report errors, missing evidence and the model’s completion claim appear separately in `evaluation.failure_reasons`.

### Visual recall

In `--trial recall`, the robot starts facing the nearest colored object. It looks once, completes at least seven actions without the camera, then reports the object's color. The report records color accuracy (`answer_correct`), adherence to the task (`protocol_ok`) and the model's own claim (`claimed_success`).

With the original six-action history, GPT-6 Luna identified all three colors. It passed two trials and finished one action early on the third. [Reports and action logs](experiments/recall-luna.jsonl)

Repeat the three trials using `OPENAI_API_KEY` from `.env`.

```bash
(
  export OPENAI_MODEL=gpt-6-luna
  for seed in 1 2 3; do
    uv run --locked --env-file .env demo.py --headless --trial recall --seed "$seed" --report "recall-luna-$seed.json" || exit 1
  done
)
```

## University robotics lab

![Cutaway of the reconstructed lab, with the Go2 among the floor markings and workstations](assets/university/cutaway.jpg)

```bash
uv run --locked demo.py --scene university --offline
uv run --locked --env-file .env demo.py --scene university --frames-dir frames "Find the checkerboard and describe what is beside it."
```

Open the `frames_dir` printed at the end of the run to view the robot's forward camera JPEGs. Each observation gets a filename with its sequence number and simulation timestamp. Frame capture is opt-in. The `--report` JSON stores image hashes.

The Go2 starts in the central aisle facing the projection screen. The two visitor chairs can slide or tip under contact. Desk frames, casters, cabinets, racks and cartons provide fixed collision surfaces. The seed controls instrument noise.

| Lab trial | What the independent scorer checks |
| --- | --- |
| `inspection` | One close image showing the folded quadruped and its support, plus the correct support in the report. |
| `patrol` | Photograph the upright checkerboard case, then the quadruped, then return to the start. |
| `clearance` | Advance at least 0.50 m within 10° of the first scan heading. Report both forward LiDAR readings and their decrease of at least 0.30 m. |
| `parallax` | Photograph the same checkerboard case from two positions at least 0.75 m apart with at least 20° of horizontal parallax around the case. |

The mission gives the nominal goals and their scoring tolerances. Target proximity and return to start allow 0.10 m, movement between positions and the change in LiDAR clearance allow 0.05 m, and angular thresholds allow 2°. A photo taken 2 cm on either side of the patrol’s 2.25 m goal counts as borderline and qualifies. The robot can proceed using an approximate sensor-supported position and report its uncertainty.

Spatial trials report each requirement under `evaluation.geometry` as `inside`, `borderline`, `outside` or `no_evidence`. The borderline band includes both edges. `geometry_nominal` records whether the original geometric conditions were met. `geometry_accepted` includes the tolerance. The final score also checks the mission’s other requirements, such as a visible target in both parallax photos and correctly transcribed LiDAR readings. [Calibration and historical scores](experiments/wyniki-luny.md#marginesy-w-ocenie-misji)

Each trial runs through `--trial` and selects the lab automatically. [Luna results by task (Polish)](experiments/wyniki-luny.md) · [Live Luna runs and reference routes](experiments/sensor-missions.md) · [Earlier camera and context comparison](experiments/university.md)

```bash
OPENAI_MODEL=gpt-6-luna uv run --locked --env-file .env demo.py --headless --trial inspection --seed 1 --report inspection-1.json
OPENAI_MODEL=gpt-6-luna uv run --locked --env-file .env demo.py --headless --trial patrol --seed 1 --report patrol-1.json
```

Open the **GLB** in Blender or another glTF viewer to inspect the room separately from the active robot. Hide `suspended_ceiling` to look down into it. The shell and furniture have separate nodes, and each desk, chair and rack can be selected individually. [Room model (.glb)](assets/university/university-lab.glb) · [Four simulated interior views](assets/university/interior-views.jpg)

The **MuJoCo scene** is the editable physics model. The shell contains the walls, floor, ceiling, open entrance and fixed wall fittings. Prop placements are in metres, with +X toward the projection screen, +Y toward the whiteboard and +Z up. [Scene](university.xml) · [Room shell](assets/university/shell.xml) · [Prop placements](assets/university/props.xml) · [Furniture definitions](assets/university/furniture.xml)

The reconstruction uses `IMG_0453` through `IMG_0460`. Assuming 600 mm ceiling tiles and checking against the doorway gives an estimated **6.0 × 5.75 m** interior and **2.95 m** ceiling. The window panes, rack fronts and several surface finishes use rectified photo details. Twelve tape marks were located from the photos, with two more inferred from the whiteboard diagram. The visible hallway ends in a modeled recess. Dimensions, chair masses and friction are estimates. [Project issue #1](https://github.com/janilowski/robot_agentic_harness/issues/1)

## Information boundary

The host runs the physics, instruments and viewer. On Linux, Bubblewrap gives the worker a separate filesystem view and PID namespace. On macOS, the built-in `sandbox-exec` runs the worker in a private working directory with an allowlist for its Python runtime, agent code and policy weights. Both launchers isolate the scene and evaluator, filter inherited credentials and communicate with the simulator over two anonymous pipes. Live missions use the network for the OpenAI API. A sandbox startup failure aborts the run.

The pipe accepts instrument reads and twelve bounded joint position targets. A simulated motor servo reads noisy encoders and applies torque at 500 Hz. The ONNX policy runs at 50 Hz inside the isolated process and estimates gravity from the accelerometer and gyroscope. The planner receives two gyro angles in degrees. `gyro_turn_this_action_deg` covers the last turn, including settling. `gyro_heading_since_start_deg` covers the mission. Both use the IMU sample at `gyro_angle_time_s`.

Leg odometry combines the encoders, IMU and loads on the four feet. It estimates net forward and left displacement in metres relative to the heading at mission start or, for `odometry_this_walk`, at the start of the walk. Each reading includes the sensor interval and accumulated disagreement between supporting feet. Shared slip and heading drift can affect all feet together. If fewer than two feet maintain contact across a sample interval or a sample is missed, displacement across that gap is unknown. A later walk with continuous support can still report its own displacement.

The LLM receives the forward left RGB image when it calls `observe`, a stereo depth summary, and body-relative range sectors when it calls `scan`. `walk` and `turn` accept relative motion requests. Each decision receives the mission, remaining budget, all previous actions with their outcomes and model-written notes, and the latest successful scan and stereo readings with timestamps and gyro headings. The planner must use the relevant onboard sensor for each measured quantity and cite its timestamp, sector or cell, value and unit where applicable. RGB is used for visual identification. An unsupported distance stays unverified. Only the immediately preceding tool exchange can include a JPEG. `complete_mission` records the agent’s own claim. Only after the process exits does an independent scorer compare that claim with the private world and pose trace.

## Simulated instruments

Mount coordinates are metres from the Go2 base origin (forward, left, up). These are representative ZED 2i wide-lens and Ouster OS1 configurations. Exact platform SKUs, mount transforms, payload inertias and noise calibration were unavailable.

| Instrument | Simulated measurement |
| --- | --- |
| ZED stereo | Front mount at x=0.255, z=0.105, left/right y=±0.06, pitched 7° down. Two rectified 512×288 RGB images (JPEG quality 88) at 5 Hz, 70° vertical FOV, 120 mm baseline and independent pixel noise. |
| Stereo depth | OpenCV StereoSGBM on the two grayscale frames reduced to 256×144, left/right consistency and texture checks, accepted range 0.30–6 m. Image thirds report median optical-axis depth and the packet reports valid coverage. Blank surfaces frequently give missing depth. |
| Ouster-style LiDAR | Top mount at z=0.18. A 360° snapshot every 0.1 s, seven elevation rings over ±22.5°, 72 azimuths, range 0.35–12 m, 1.5 cm Gaussian range noise and 1% dropout. Only beam distances leave the transducer. |
| IMU | Menagerie’s body-mounted IMU site. Specific force and angular rate sampled for the 50 Hz policy with seeded bias, white noise and clipping. No global heading sensor. |
| Encoders and feet | Position and velocity per joint for the 500 Hz servo and 50 Hz policy. Four touch pads report noisy normal load (0–300 N) at the feet. |

The virtual optics use fixed pinholes. The LiDAR omits spinning-scan distortion, surface reflectivity and multipath. Sensor rates, ranges and beam counts are reduced for this CPU demo. To extend the rig, add a trusted transducer in `configure_rig` and register its acquisition callback and rate through `Rig.register_sensor`. RealSense active stereo and Prophesee event streams would need their own measurement models. The same sensor/position-target interface can be implemented by a different backend. [Stereolabs optics](https://support.stereolabs.com/articles/8809264540-what-is-the-camera-focal-length-and-field-of-view) · [ZED specifications](https://docs.stereolabs.com/docs/products/cameras/zed/specifications) · [OS1 datasheet](https://data.ouster.io/downloads/datasheets/datasheet-revc-v2p1-os1.pdf)

## Bounds and validation

Each episode allows 75 simulated seconds, a 480-second worker communication deadline, 16 model decisions, 384 output tokens per decision and eight camera images sent with high detail. Up to 16 SDK counting requests enforce a cumulative limit of 48,000 input tokens before generation. SDK retries are disabled. Each instrument retains only its latest bounded sample. The native viewer shows each motion as it happens. Physics pauses while the model deliberates.

On macOS, run `uv run --locked python -m unittest discover -s tests -v`. On Fedora, select software EGL before starting the tests:

```bash
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=true LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python -m unittest discover -s tests -v
free -h
systemd-run --user --scope -p MemoryMax=1800M -p MemorySwapMax=0 -p CPUQuota=150% timeout -k 5 500 .venv/bin/python demo.py --offline
```

Tests include a textured calibration wall, encoder/IMU-only walking, foot contacts and signed turns. Changing an occluded object’s position, name and color and moving a spectator camera must leave every onboard packet identical for the same noise seed. Tests also launch the actual isolated process and probe private files, imported modules, credentials and inherited descriptors.

In the five-second gait check at a commanded 0.5 m/s, the original controller advanced 2.02 m. With sensor-only inputs it advanced 2.08 m and each foot changed contact state 27–29 times. The seed-42 offline viewer run peaked at 782 MiB across the process group and produced a report byte-identical to two headless runs.

The robot XML and meshes come from MuJoCo Menagerie (`79a68d4`); the viewer uses reduced-detail visual meshes. The 771 KB flat-terrain policy is `diasAiMaster/unitree-go2-velocity-flat` (`9a723b7`). Both licenses are included under `assets`. [Menagerie Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_go2) · [Pretrained policy and configuration](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat/tree/9a723b7ab0784cd86abb942836aa1f208ddde891)
