# Haptic Policy Learning

Code for **When Vision Falls Short: Haptic Feedback in Demonstrations for Contact-Rich Manipulation**.

This repository brings together haptic demonstration collection, FANUC robot control, and flow-matching policy learning. This public code snapshot is assembled from the three collaborators' `JGH` branches. The unified layout has not yet been validated end-to-end on the robot.

The study examines how haptic feedback during demonstration collection affects learned contact behavior as visual contact information becomes less informative. Haptic feedback to a human demonstrator and force observations supplied to a policy are separate experimental choices; use the appropriate task configuration rather than treating them as interchangeable.

## System overview

```text
Demonstration collection
  Windows / Geomagic Touch  <---->  Ubuntu / FANUC control  <---->  FANUC RTOS
                                        |
                           synchronized robot and camera recordings
                                        |
                              dataset conversion
                                        |
                                 policy training
                                        |
Policy execution                       checkpoint
  Ubuntu deployment client  <---->  RoboPolicy inference server
             |
         FANUC RTOS
```

The repository is unified; the operating systems and Python environments are not. Install only the module needed on each computer. The default deployment launcher starts inference locally on the Ubuntu computer; a separate training workstation can produce checkpoints for that computer. The robot-side RTOS/Simulink program, vendor SDKs, hardware calibration, datasets, and checkpoints are external dependencies.

## Modules

| Directory | Purpose | Runtime |
|---|---|---|
| [teleoperation](teleoperation/README.md) | Touch device interface, haptic feedback, telemetry, and demonstration recording tools | Windows, OpenHaptics, C/C++ and Python |
| [robot_control](robot_control/README.md) | FANUC bridge, controller, camera recording, data conversion, deployment client | Ubuntu, Python, RealSense |
| [policy_learning](policy_learning/README.md) | Dataset loaders, flow-matching policies, training, and inference server | Python 3.10+, PyTorch, GPU |
| [configs](configs/README.md) | Shared configuration guidance and local environment example | User-specific configuration |
| [docs](docs/RELEASE_NOTES.md) | Integration notes, provenance, exclusions, and validation status | Documentation |

## Setup

### Windows teleoperation

Install the Touch drivers, OpenHaptics SDK, and Visual Studio C++ build tools separately. Follow [teleoperation setup](teleoperation/README.md) and the [Windows/Ubuntu procedure](teleoperation/docs/windows-ubuntu-procedure.md). Vendor installers and manuals are not redistributed here.

From PowerShell in `teleoperation/`:

```powershell
.\0-env\run-device-query.ps1
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1
```

Set the network endpoints, coordinate conventions, force scaling, and workspace limits for your own setup before connecting the robot. Existing internal procedures contain lab-specific examples, not universal settings.

### Ubuntu control

From `robot_control/`, create the control environment using `environment-realsense.yml`. Follow the module README for camera and controller setup. The inherited environment specification may need platform-specific adjustments.

```bash
conda env create -f environment-realsense.yml
```

### Policy learning

Install dependencies in a separate environment; the policy module retains its own `pyproject.toml` and `uv.lock`.

```bash
cd policy_learning
uv sync --python 3.10 --all-extras
```

The inherited robot deployment launcher uses Conda environments named `robopolicy` and `fanuc-realsense`. For that launcher, install the policy package and its dependencies into `robopolicy`, or adapt the launcher to your environment. A `uv` environment alone does not satisfy the launcher's Conda requirement.

## Workflow

### 1. Collect demonstrations

Start the robot RTOS and configure the hardware according to the lab procedures. Start the Ubuntu controller and the Windows haptic GUI. Choose one recording workflow: the Ubuntu camera recorder documented in `robot_control/README.md`, or the Windows recorder in `teleoperation/3-dataset-recorder/README.md`. Do not run both camera recorders against the same devices.

The unified conversion command below targets **Ubuntu `dataset/batch_*` recordings**. Windows episode recordings require their own conversion path; matching camera names alone does not establish format compatibility.

### 2. Convert an Ubuntu recording batch

Run from the repository root with the control Python environment active:

```bash
conda activate fanuc-realsense
./scripts/convert.sh /absolute/path/to/batch_directory
```

This writes data to `policy_learning/data/fanuc_haptic` and a corresponding generated training configuration to `configs/generated/fanuc_haptic.json`. It validates the converted dataset afterward. It does not overwrite existing data by default. Additional converter arguments are forwarded, for example `--task-slug square_haptic` or `--rotation-encoding yaw`. Keep the chosen representation consistent at deployment.

### 3. Train a policy

Use the policy environment and the configuration generated by conversion:

```bash
source policy_learning/.venv/bin/activate
./scripts/train.sh configs/generated/fanuc_haptic.json
```

The wrapper sets the working directory to `policy_learning` and exposes its `src` directory. Outputs follow the supplied configuration. Existing task configurations and analysis tools remain in that module for review; they are not yet a curated mapping of every paper table to a runnable command.

### 4. Deploy a checkpoint

Deployment requires the actual robot setup, a compatible checkpoint/configuration pair, calibrated anchors, and the original controller prerequisites. From the repository root:

```bash
CHECKPOINT=/absolute/path/to/checkpoint.pt \
CONFIG=/absolute/path/to/matching_config.json \
./scripts/deploy.sh --anchor /absolute/path/to/anchor.json
```

The wrapper finds `policy_learning` within this repository. The inherited launcher starts its inference server on localhost by default. It does not implement automatic deployment to a remote GPU computer. See [deployment details](robot_control/DEPLOYMENT.md) for action representation, history padding, force compensation, camera freshness, and operator controls. Keep the inference service on a trusted local network; its inherited protocol uses Python pickle and is not an internet-facing API.

## Reproducibility and release status

- Exact upstream repositories, branch names, and commits: [SOURCE_PROVENANCE.md](docs/SOURCE_PROVENANCE.md).
- Imported file hashes and every excluded file: [source-manifest.json](docs/source-manifest.json).
- Integration changes and remaining work: [RELEASE_NOTES.md](docs/RELEASE_NOTES.md).
- Checks performed on this draft: [VALIDATION.md](docs/VALIDATION.md).
- Source environment details and historical commands remain in the module READMEs. Prefer the root workflow for the new directory layout.

Data, trained checkpoints, and vendor components are intentionally not bundled. Do not interpret a syntactically valid script as evidence that the robot workflow has been tested.

## Authors and licensing

The manuscript's current author list is Guanhua Ji, Yixiao Wang, Ryoga Yuzawa, Jiake Wang, Boyuan Liang, Mingrui Yu, and Masayoshi Tomizuka. Guanhua Ji and Yixiao Wang contributed equally. Code originates from repositories maintained by Ryoga Yuzawa and Yixiao Wang, including the `JGH` branch contributions; authorship and existing source notices are preserved.

No new blanket open-source license is granted by this repository. Existing contributor and third-party rights remain applicable. Public access does not itself grant redistribution rights. See [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
