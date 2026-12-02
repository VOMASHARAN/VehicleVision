# VehicleVision — Phase 0 / Phase 1 starter

This starter only prepares the project and verifies the local RF-DETR installation. It does not generate videos or include model weights.

## Target environment
- Ubuntu 24.04 under WSL2 or native Linux
- Python 3.12 (Python 3.10+ is supported by RF-DETR)
- NVIDIA GPU with a working NVIDIA driver

## Create and activate the environment

```bash
cd ~/projects/vehiclevision
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install rfdetr opencv-python-headless supervision
```

Install the additional tracking and visualization packages in a later phase after detector verification:

```bash
python -m pip install supervision trackers
```

## Verify GPU and RF-DETR

```bash
python scripts/check_environment.py
```

Then test an actual image (for example, a frame extracted from an actual traffic video):

```bash
python scripts/smoke_test_rfdetr.py --image data/test_vehicle.jpg --threshold 0.35
```

The first model construction downloads the pretrained RF-DETR checkpoint automatically. Keep the machine online for this first run.

## Directories
- `data/videos/` — real source videos only
- `models/` — explicitly downloaded or fine-tuned model files
- `outputs/` — generated annotated outputs and reports
- `scripts/` — setup and verification scripts
- `src/vehiclevision/` — application source code (to be built in later phases)

Do not commit virtual environments, source datasets, model checkpoints, or output videos to Git.
