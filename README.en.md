[한국어](README.md) · **English**　·　[Source history](SOURCES.md) · [Checks](.github/workflows/offline.yml)

# K1 · FetchMan locomotion and XR-1 arm control

## When to use it

In this MuJoCo task, K1 walks to a shelf, lifts a box with both hands and carries it to a table. Walking and grasping use different joint orders, so the handoff must preserve the physical pose.

> **Example** · The second walking input is left hip roll. The arm controller expects right hip pitch in that slot. Copying the array directly would send a valid angle to the wrong joint.

## How it works

| Source by feature | What the code does |
| --- | --- |
| [Approach](simulation/navigation/capture_handoff.py#L3-L13) | FetchMan predicts where to walk and SONIC controls the gait. Save the simulation state, including positions and velocities, just before grasping. |
| [Hand off](robot_state.py#L20-L27) | `xr1_joints()` reorders 23 angles by name. Missing or duplicate joints stop the conversion. |
| [Evaluate](check_results.py#L10-L28) | XR-1 controls the arms. Score lift, retention during transport and stable placement separately. |

**My contribution** · I integrated locomotion and arm control and tested the joint conversion. In ten stationary-box trials, K1 lifted nine boxes, carried five and placed three stably.

[Architecture](#system-architecture) · [Quick start](#quick-start)

## System architecture

[한국어](README.md#시스템-아키텍처) · **English**

The walking and grasping controllers use different joint orders. **Matching 23 angles by joint name** and restoring the MuJoCo snapshot lets the robot repeat a grasp from the same pose without walking back to the shelf.

[![K1 · MuJoCo · State transfer from walking to grasping](docs/architecture/system.svg)](docs/architecture/system.svg)

<details>
<summary>How each step works</summary>

1. **Walk to the shelf** · FetchMan updates local waypoints from successive images and robot state. SONIC controls the gait until body speed and foot contact meet the handoff conditions.
2. **Preserve physics** · Capture positions, velocities, simulation time and solver settings. Restoring this snapshot lets a grasp be retried from the same approach without repeating the walk.
3. **Translate the pose** · The first 23 of 28 values are joint angles. `xr1_joints()` pairs them with navigation joint names and emits them in XR-1 order. Missing or duplicate names stop conversion.
4. **Manipulate and evaluate** · XR-1 lifts the box. Monitor both contacts during transport and require half a second of stability after release. The quick start checks joint conversion and existing records offline.

</details>

<details>
<summary>View detailed flow · Mermaid</summary>

```mermaid
flowchart TB
    A(["Head camera · Previous and current RGB frames"])
    B(["Robot state · 23 joint angles, 3 angular rates, 2 contacts"])
    C["FrozenDINO + mask · Locate the box in both frames"]
    D["Body state · 28 measurements"]
    E["FetchMan · Predict waypoints, alignment and task phase"]
    F{"SONIC approach · 10 of 10 · Check body speed and foot contact"}
    G[("MuJoCo snapshot · Save positions, velocities and solver state")]
    H["xr1_joints() · Match 23 joints by name"]
    I["XR-1 grasp · Check both hands remain in contact during lift"]
    J["Carry with FetchMan and SONIC · Monitor the grip as the robot walks"]
    K(["XR-1 placement · 3 of 10 · Box stays stable for 0.5 s after release"])
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A,B,G source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class C,D,E,H,I,J operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class F decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class K result
    A -->|"RGB × 2"| C
    B -->|"state"| D
    C -->|"features · masks"| E
    D -->|"state vector"| E
    E -->|"local targets"| F
    F -->|"snapshot"| G
    F -->|"joint angles"| H
    G -->|"restore"| I
    H -->|"arm state"| I
    I -->|"9 of 10 lifted the box"| J
    J -->|"5 of 10 completed the carry"| K
```

</details>

<details>
<summary>Source files</summary>

[`robot_state.py`](robot_state.py) · [`capture_handoff.py`](simulation/navigation/capture_handoff.py) · [`grasp_live.py`](simulation/manipulation/grasp_live.py) · [`check_results.py`](check_results.py)

</details>

## Quick start

<details>
<summary>Get this branch</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/k1-mujoco-fetchman-xr1.git
cd k1-mujoco-fetchman-xr1
```

</details>

**Python 3.12** · From the repository root

```bash
python3 robot_state.py state.json --output outputs/joints.json
python3 -m unittest -v test_offline
```

The conversion writes 23 joints to `outputs/joints.json` and three tests pass without model weights.

### Run the full workflow

Create a Python 3.12 environment and run `python -m pip install -r requirements.txt`. With authorized access, run `bash get_weights.sh fetchman`. Use `python demo.py` to predict waypoints for a saved observation. Full transport requires separate gait and arm controllers.

## Demonstration

[![Case 02 in MuJoCo at double speed](videos/k1-case02.gif)](videos/k1-case02.mp4)

**Case 02** · [Watch at original speed](videos/k1-case02.mp4) · Grasp at 36.9 s → carry at 43.3 s → lower at 58.0 s → release by 64 s

## Where did the sequence break down?

| Stationary box | Approach | Two-hand grasp | Carry | Stable placement |
|---|---:|---:|---:|---:|
| Cumulative passes across 10 trials | 10 | 9 | 5 | 3 |

The biggest loss came after lifting. Case 4 timed out, case 6 left the allowed corridor and cases 9 and 10 lost bilateral contact while walking. In cases 2, 3 and 5 the box remained stable on the table for at least 0.5 s after release. [Initial conditions](results/scenario_manifest.json) · [Failure log](results/cases.csv)

## What the public checks verify

The first command reads 23 joint angles, three angular velocities and two binary foot contacts. The [tests](test_offline.py) check joint identity, reject malformed states and reconcile the scenario manifest, per-case CSV and summary. These checks audit the recorded trials without replaying the simulator.

## Follow a trial through the code

| Stage | Interface and decision |
|---|---|
| [FetchMan](fetchman/train_merged.py) | Two RGB frames 0.32 s apart, masks and proprioception inform local waypoint and phase predictions. |
| [Handoff](simulation/navigation/capture_handoff.py) | Save the approach state so the grasp controller can start from the same pose. [Joint conversion](robot_state.py) maps the navigation order to XR-1. |
| [Grasp](simulation/manipulation/grasp_live.py) | Evaluate XR-1 arm outputs against contact and sustained lift. |
| [Carry](simulation/control/train_rolling_loaded_fetchman.py) | Predict short paths while carrying the load. Check progress and grip during locomotion. |
| [Placement](simulation/manipulation/table_xr1.py) | Release the object and check table stability. [Trial runner](simulation/validation/run_campaign_local.py) records each stage. |

## Model and simulation dependencies

The recorded FetchMan checkpoint at step 3,400 had a [2.52 cm mean target error](weights/fetchman/metrics.json). A [retraining run](results/retrain-100/metrics.json) measured 2.54 cm on the same split. Both measure predicted alignment targets. Placement depends on the full control sequence.

Model weights and training examples require separate access. With authorized GitHub CLI credentials, install [the requirements](requirements.txt) in a Python 3.12 virtual environment, run `bash get_weights.sh fetchman`, then `python demo.py`. The cached input should produce a first local waypoint near (0.178, 0.024) m. [XR-1](xr1/README.md) requires its own base model and environment. Full [MuJoCo evaluation](simulation/README.md) also depends on the K1 scene, calibration files and SONIC runtime.
