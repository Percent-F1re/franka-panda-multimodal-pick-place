# Franka Panda Pick-and-Place — Frozen SAC, DLS / OSC & Multimodal Perception

A robotic manipulation project built on the original MuJoCo Menagerie Franka Panda and a custom robosuite environment. One frozen 46D-to-4D SAC policy is evaluated with two interchangeable controllers, progressively reconstructed observations, and a sensor-driven post-placement retreat and return supervisor.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 3.9.0](https://img.shields.io/badge/MuJoCo-3.9.0-00897B)](https://mujoco.org/)
[![robosuite 1.5.2](https://img.shields.io/badge/robosuite-1.5.2-475569)](https://robosuite.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-SAC-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)

**Frozen SAC policy · Zero-shot DLS / OSC transfer · RGB-D and contact fusion · Autonomous pick–place–return**

## Final system demo — DLS vs OSC

<p align="center">
  <a href="assets/demos/multimodal_comparison.mp4"><img src="assets/demos/multimodal_comparison.gif" alt="Final multimodal pick-place-return with DLS and OSC, seed 680009" width="960"></a>
</p>

<p align="center"><strong>DLS position control (left) · OSC torque control (right)</strong><br>
Pick → Lift → Transfer → Place → Retreat → Return<br>
<a href="assets/demos/multimodal_comparison.mp4">Watch the full-resolution MP4</a></p>

Both panels show the final multimodal system with the retreat-and-return supervisor enabled, using the same frozen SAC checkpoint and matched initial conditions (seed **680009**). Both controllers passed online confirmation, the independent physical audit and the return criterion in the archived nominal benchmark. This is a selected simulation demonstration, not an estimate of success rate.

## Highlights

- **Zero-shot controller transfer:** the original DLS-trained SAC is reused with DLS position control and robosuite OSC torque control, without retraining.
- **Progressive observation reconstruction:** 16 object-related dimensions reconstructed from dual-view RGB-D, tactile and table-force sensing, robot kinematics and task commands in the final system; no direct object-state truth enters the final Actor or online supervisor.
- **Autonomous retreat and return:** release detection and a finite-state supervisor stop SAC actions, reset the control reference, retreat vertically and return to the initial end-effector position.
- **96% DLS / 92% OSC** complete task success in 100 paired nominal simulation cases per controller (seeds 680000–680099).
- **1,400 domain-randomized simulation episodes:** seven physical/task scenarios, with 87.6% DLS and 79.7% OSC equal-scenario average success.
- **ROS 2 integration:** original state-based simulation telemetry, RViz2 visualization and rosbag2 playback.

> Scope: all quantitative results are from simulation. Virtual sensors have real-world counterparts, but actual hardware deployment, nonideal sensor calibration and real-robot safety are not yet validated.

## Demonstrations

The three stages use the same frozen SAC checkpoint. The controllers execute independent closed-loop trajectories. Selected demo cases illustrate system behavior; aggregate performance is reported separately in [Experimental results](#experimental-results).

| Stage | Demonstration | Full video |
|---|---|---|
| 1 — State-based | Original simulation-state observations with DLS and OSC | [DLS MP4](assets/demos/sac_dls.mp4) · [OSC MP4](assets/demos/sac_osc.mp4) |
| 2 — RGB-D assisted | Dual-view RGB-D object tracking and partial observation reconstruction | [RGB-D comparison MP4](assets/demos/rgbd_comparison.mp4) |
| 3 — Multimodal autonomous | Full observation reconstruction with release, retreat, return and verification (seed 680009) | [Final comparison MP4](assets/demos/multimodal_comparison.mp4) |
| Retreat ablation | DLS without / with the retreat supervisor (seed 680003) | [Retreat comparison MP4](assets/demos/retreat_comparison.mp4) |

### Stage 1 — State-based policy transfer

| SAC + original DLS position control | SAC + robosuite OSC torque control |
|:---:|:---:|
| [![State-based DLS demo](assets/demos/sac_dls.gif)](assets/demos/sac_dls.mp4) | [![State-based OSC demo](assets/demos/sac_osc.gif)](assets/demos/sac_osc.mp4) |

The original DLS-trained policy is reused under both controllers without retraining. This stage uses simulation-state observations.

### Stage 2 — RGB-D assisted policy execution

<p align="center">
  <a href="assets/demos/rgbd_comparison.mp4"><img src="assets/demos/rgbd_comparison.gif" alt="Dual-view RGB-D assisted DLS and OSC comparison" width="960"></a>
</p>

<p align="center"><a href="assets/demos/rgbd_comparison.mp4">Watch the RGB-D comparison (MP4)</a></p>

The `position_velocity` mode reconstructs object position, velocity and relative geometry from RGB-D measurements; simulation-provided contact/history fields and the task target are still retained. The full multimodal system at the top of this README removes these remaining direct object-related inputs.

For recording, run `python -m tools.record_rgbd_demo --help`; figures can be regenerated with `python -m tools.generate_release_figures` when the archived source data are available.

## Three supported system stages

| System | Observation source | Task execution | DLS | OSC |
|---|---|---|---:|---:|
| State-based | Original simulation observations | Original pick-and-place | 84% | 81% |
| RGB-D assisted (`position_velocity`) | 11 reconstructed dimensions; five direct contact/history dimensions and simulator-provided target retained | Original termination and audit | 86% | 88% |
| Multimodal autonomous (V6.5.1) | All 16 object-related dimensions reconstructed | Sensor-driven release, retreat, return, verification | **96%** | **92%** |

Each row reports 100 cases per controller. The first two use seed 42000; the last uses seed 680000 and an extended execution protocol with a 100 N sampled-force guard. They are **not** a three-way matched ablation. See the paired retreat comparison below for a controlled comparison of the task supervisor. The original state-based benchmark reported 100/100 vs 99/100 lift/transfer events and mean final XY error of 5.56 vs 14.46 mm; exact McNemar p = 0.690. Original MuJoCo vs robosuite DLS same-action maximum end-effector difference was approximately 0.084 mm in the analyzed episode ([State-based benchmark](results/state_based_baseline.json)).

![Observation reconstruction](assets/plots/observation_reconstruction.png)

The plot counts dimensions whose numeric values are reconstructed, not a claim that Stage 2 is privileged-free: its relative target calculation still uses the simulator's task target. Stage 3 obtains the nominal target from the measured initial object position plus the commanded displacement. Randomized target offsets are task commands, not hidden object state.

## System architecture

```mermaid
flowchart TD
    SIM[Franka Panda / custom MuJoCo environment]
    SIM --> RGB[Dual-view RGB-D]
    SIM --> TOUCH[Independent left / right touch]
    SIM --> TABLE[Table normal-force sensor]
    SIM --> ROBOT[Robot state and command history]
    RGB --> EST[Geometry, KF and multimodal state estimator]
    TOUCH --> EST
    TABLE --> EST
    ROBOT --> EST
    CMD[External task command] --> EST
    EST --> SAC[Frozen SAC: 46D to 4D]
    EST --> SUP[Release gate / retreat / return supervisor]
    SAC --> SW[Action selection and control handover]
    SUP --> SW
    TABLE --> GUARD[100 N / two-sample guard]
    GUARD --> SW
    SW --> DLS[6D Jacobian DLS: position servos]
    SW --> OSC[OSC_POSE: torque actuators]
    DLS --> SIM
    OSC --> SIM
    EST --> VERIFY[Sensor-based final confirmation]
    SIM -. evaluation only .-> AUDIT[Independent physical audit]
```

We use the **original MuJoCo Menagerie Panda model**, not robosuite's default `Lift` Panda. The seven original arm joint servos are explicitly reconfigured as torque actuators for OSC while retaining force limits; the original tendon gripper is unchanged. The policy outputs XYZ increments (±1 cm per 0.04 s) and a continuous absolute gripper command. The original SAC was trained with DLS; the OSC `q_cmd` observation contains a shadow DLS reference for compatibility, not executed joint commands. Both controllers retain their original implementations.

The final supervisor keeps the gripper open after release, rebases the references from measured robot state, retreats at least 80 mm, returns in XY at clearance height, and checks estimated 3D hand/object/table clearance before descending to the initial XYZ position. Return tolerance is 5 mm; the final observation window is 1 s. This is not a full-arm collision planner.

### RGB-D perception

![Actual dual-view RGB-D recordings and geometric reconstruction](assets/plots/rgbd_pipeline.png)

Actual archived simulator images: RGB, depth visualization, raw HSV mask, filtered world-frame point clouds and fitted cube center. The pipeline uses calibrated camera geometry, workspace filtering, connected components, plane fitting and a known 40 mm cube; a constant-velocity Kalman filter estimates velocity. Under the seven physical randomization scenarios, Actor-frame XY localization RMSE was approximately 0.9–1.1 mm in simulation.

### Observation layout

| Inputs | Dimensions | Final source |
|---|---:|---|
| Joint position / velocity / reference | 21 | Robot state and controller records |
| End-effector position / velocity | 6 | Robot kinematics |
| Gripper opening / command and progress | 3 | Encoder and task/controller records |
| Object position / velocity | 6 | RGB-D and tracking / KF |
| Relative object / target position | 5 | Geometry and task command |
| Lift / transfer history | 2 | Estimated history |
| Table / left / right contact | 3 | Force and touch fusion |
| **Total** | **46** | **Same frozen policy interface** |

The physical audit uses simulator truth for evaluation only in Stage 3. It keeps the original 40 mm lift, 35 mm transfer, 20 mm placement XY tolerance, table support, finger release, velocity and drift checks. Aborted or incomplete tasks count as failures; online confirmation is a separately reported signal.

## Experimental results

### Post-placement retreat ablation

Post-placement force-triggered aborts motivated the addition of an explicit retreat-and-return supervisor. The new supervisor interrupts residual policy/servo motion and explicitly retreats before returning home. Both conditions use the same 100 N threshold (two consecutive 40 ms samples), frozen policy and paired initial conditions.

![Post-placement retreat ablation](assets/plots/retreat_ablation.png)

| Metric | DLS without | DLS with | OSC without | OSC with |
|---|---:|---:|---:|---:|
| Physical success | 63/100 | **96/100** | 88/100 | **92/100** |
| Confirmed and audited | 56/100 | **96/100** | 78/100 | **92/100** |
| Force-triggered aborts | 25 | **4** | 0 | 0 |
| Mean sampled task peak table force | 43.14 N | **10.99 N** | 12.52 N | **9.30 N** |

DLS success increased by 33 percentage points and mean sampled task peak force decreased by 74.5%; this is a paired system-level comparison with an extended return protocol. DLS exact McNemar p = 2.33e-10 for physical success. OSC physical success improvement is not statistically significant (p = 0.125). Force statistics reflect sampled, potentially truncated rollouts and do not demonstrate hardware safety.

![Recorded force trace of DLS seed 680003](assets/plots/retreat_force_example.png)

Representative matched case, not a population average. See [paired results](results/v651_paired_100/summary.csv) and [paired tests](results/v651_paired_100/paired_comparisons.csv).

### Representative retreat comparison — DLS, seed 680003

<p align="center">
  <a href="assets/demos/retreat_comparison.mp4"><img src="assets/demos/retreat_comparison.gif" alt="DLS paired retreat ablation, without retreat on the left and with retreat on the right" width="960"></a>
</p>

<p align="center"><strong>Without retreat (left) · With retreat and return (right)</strong><br>
<a href="assets/demos/retreat_comparison.mp4">Watch the full comparison (MP4)</a></p>

In this archived paired case, the baseline stopped with a table-force overload, whereas the final system completed the task, returned home and passed online confirmation and the physical audit. The force trace above corresponds to the same seed.

### Domain randomization

The final system reuses the original seven predeclared physical/task scenarios. The Actor and perception settings stay fixed; the randomized mass and friction are not passed to the policy. Both controllers receive the same sampled parameters within each scenario.

![Multimodal physical domain randomization](assets/plots/multimodal_domain_randomization.png)

| Scenario | Mass scale | Friction scale | Start XY | Target XY jitter | Original DLS / OSC | Final DLS / OSC |
|---|---|---|---|---|---:|---:|
| Baseline | 1 | 1 | ±40 mm | 0 | 84 / 81% | **96 / 86%** |
| Mass | 0.6–1.4 | 1 | ±40 mm | 0 | 88 / 86% | **98 / 91%** |
| Friction | 1 | 0.5–1.5 | ±40 mm | 0 | 81 / 83% | **97 / 90%** |
| Object XY | 1 | 1 | ±60 mm | 0 | 69 / 71% | **76 / 75%** |
| Target XY | 1 | 1 | ±40 mm | ±20 mm | 87 / 78% | **98 / 77%** |
| Combined mild | 0.8–1.2 | 0.8–1.2 | ±50 mm | ±15 mm | 76 / 85% | **85 / 80%** |
| Combined hard | 0.6–1.4 | 0.5–1.5 | ±60 mm | ±30 mm | 58 / 53% | **63 / 59%** |

Final evaluation: 7 scenarios × 2 controllers × 100 episodes, seeds 690000–690099. Original values are historical author-reported results from seed 42000 with different observation and execution protocols; they are not a paired comparison with the final system. The final nominal result in this new cohort is 96% / 86%, distinct from the earlier 96% / 92% nominal ablation cohort. Across the 1,400 tasks, 1,187 entered the return stage and all returned; 1,171 passed the full physical audit. Nine positive online confirmations disagreed with the physical audit. See [design](results/v651_dr_final_100/design.csv), [results](results/v651_dr_final_100/summary.csv), [paired tests](results/v651_dr_final_100/paired_comparisons.csv) and [perception aggregates](results/v651_dr_final_100/perception.json). Full DR traces are not included in this release.

Original state-based robustness details: [original published analysis](https://github.com/Percent-F1re/franka-panda-manipulation/blob/main/results/V3_ROBUSTNESS_RESULTS.md). The historical raw V3 episode logs are not included in this release.

## Installation and quick start (Windows PowerShell)

Use Python 3.11 in a separate environment. The exact author-reported dependency snapshot is [requirements-lock.txt](requirements-lock.txt) (including the original robosuite Git commit). Package availability and GPU drivers can differ by platform; the cleaned package has not been tested with a fresh native installation here.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

The original project intentionally does not publish private policy weights. Obtain your authorized original 46D/4D SAC checkpoint and place it at `models/sac_pickplace_best.zip`; see [checkpoint requirements and SHA256](models/README.md). Exact numerical results require the historical checkpoint. Original Menagerie assets and source task XML are included, together with their license. Derived XML files are generated on demand.

Run all commands from the repository root using `python -m ...`. The `src` package initializes the original flat module imports to preserve the frozen algorithm files and their hashes.

First run the installation checks:

```powershell
python -m tests.smoke_sac_robosuite_exact
python -m tests.smoke_dls_osc --mode both --seed 42000 --steps 5
```

To run the regression suite (requires the model assets for asset-specific checks):

```powershell
python -m unittest discover -s tests -t . -v
```

### Stage 1 — original state-based control

```powershell
python -m src.compare_dls_vs_osc --model models/sac_pickplace_best.zip --controller both --episodes 5 --seed 42000 --post-hold target --out evaluation/state_based_5
```

### Stage 2 — RGB-D assisted control

```powershell
python -m src.eval_rgbd_sac --phase eval --model models/sac_pickplace_best.zip --controller both --episodes 5 --seed 42000 --width 320 --height 240 --color blue --modes clean,position_velocity --out evaluation/rgbd_assisted_5 --save-physics-traces
```

### Stage 3 — final autonomous multimodal control

Run the final controller on the first five historical nominal conditions, with source and checkpoint validation against the archived reference:

```powershell
python -m src.eval_domain_randomization_v651 --controller both --scenarios baseline --episodes 5 --seed 680000 --reference results/v651_paired_100 --model models/sac_pickplace_best.zip --out evaluation/multimodal_5
```

The output includes `baseline_reference_check.json`; expect 10 matched cases and `all_match: true` when reproducing the original Windows setup. A mismatch should be investigated, not ignored. Outputs must be new or empty directories. See [full benchmark commands](docs/REPRODUCIBILITY.md).

## ROS 2 integration — Panda digital twin visualization

The original ROS 2 Humble integration connects the state-based SAC simulation on Windows to ROS 2 under WSL2 Ubuntu via UDP telemetry.

```mermaid
flowchart LR
    SAC[Frozen SAC + DLS / OSC] --> SIM[MuJoCo / robosuite]
    SIM --> RUN[ROS 2 demo runner]
    RUN -->|UDP telemetry| BR[panda_ros2_bridge]
    BR --> TOP[ROS 2 topics / clock]
    TOP --> AD[Joint adapter / robot_state_publisher]
    AD -->|TF2| RV[RViz2]
    TOP -->|MarkerArray| RV
    TOP --> BAG[rosbag2]
    SRV[Reset episode service] --> BR
    BR -->|Episode control| RUN
```

Features: joint/end-effector/object/target state and SAC-action telemetry; `/panda/reset_episode`; URDF/RViz2 visualization, TF2, markers, rosbag2 recording and synchronized simulation time. The [ROS 2 setup and commands](ros2_ws/README.md) describe the original system. Original [DLS ROS 2 demo](assets/demos/panda_ros2_dls.mp4) and [OSC ROS 2 demo](assets/demos/panda_ros2_osc.mp4) show visualization, not additional benchmark trials. Multimodal ROS 2 execution has not been validated.

| DLS in RViz2 | OSC in RViz2 |
|:---:|:---:|
| [![DLS ROS 2 digital twin](assets/demos/panda_ros2_dls.gif)](assets/demos/panda_ros2_dls.mp4) | [![OSC ROS 2 digital twin](assets/demos/panda_ros2_osc.gif)](assets/demos/panda_ros2_osc.mp4) |

## Repository structure

```text
src/                   Core policy, perception, control and benchmark modules
envs/                  Original task environment and interchangeable controllers
legacy_original_model/ Menagerie assets, task XML and upstream license
legacy_reference/      Original Stage 1–4 training/reference sources
models/                Local frozen SAC checkpoint instructions
ros2_ws/               ROS 2 integration (original system)
results/               Formal experiment exports and selected trace/preview data
assets/plots/          Data-backed README figures
assets/demos/          Recorded simulation demonstrations (GIF and MP4)
tools/                 Figure generation, recording and trajectory utilities
tests/                 Offline regression and physical smoke tests
```

Main entry points: `src/compare_dls_vs_osc.py`, `src/eval_rgbd_sac.py`, `src/eval_domain_randomization_v651.py`. The paired return benchmark uses `src/eval_multimodal_v65.py`. Some internal filenames retain development version numbers intentionally: the final evaluator and frozen source-hash verification rely on their exact bytes. These are implementation dependencies and formal ablation support, not additional supported releases. No experimental visual-SAC, BC, DAgger, grasp fine-tuning or residual-policy branches are needed.

## Limitations

- Simulated sensor readings are not validated hardware measurements. Real RGB-D extrinsics, tactile/force calibration, timing, actuation and safety require separate integration and validation.
- The 100 N rule is a simulation diagnostic guard, not a certified safety limit; isolated extreme samples can escape the two-sample rule. Return clearance checks cover a conservative hand/finger envelope rather than the entire arm.
- Physical domain randomization changes object/task conditions, not real-sensor noise. The original fixed transfer-history threshold can be inconsistent with some short randomized target displacements.
- The original and final protocols differ. Separate experiment cohorts must not be pooled as matched evidence. The reported success rates are not guarantees for other tasks or unseen hardware.
- The exact model is private by default; independent users need authorized weights or their own training. The original training script is preserved, but new experiments do not retrain the Actor.

## License and attribution

Copyright © 2026 Percent-F1re.

The original source code authored for this project is licensed under the [Apache License, Version 2.0](LICENSE). See the root `LICENSE` for the full terms and [NOTICE](NOTICE) for project attribution.

Third-party software, reference code, robot models and assets remain subject to their respective licenses and copyright notices. In particular:

- The Franka Emika Panda model and meshes derive from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) under Apache-2.0. The [upstream model license](legacy_original_model/franka_emika_panda/LICENSE) is preserved separately; task-specific XML modifications are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- MuJoCo, robosuite, Stable-Baselines3, Gymnasium, PyTorch, OpenCV and ROS 2 are external dependencies or upstream projects and retain their own licensing terms. Any third-party reference code retains its original notices and terms.
- The original pretrained SAC checkpoint is private, is not distributed with this repository, and is not licensed by the project's source-code license. See [model requirements](models/README.md) for the checkpoint interface and verification hash.

The Apache-2.0 grant applies to the project's original source code, not to third-party materials beyond the rights granted by their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for further attribution.
