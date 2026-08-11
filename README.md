# Helipad State Detection

EfficientSAM3 (SAM3-LiteText) for detection + **MixFormerV2-S** for tracking.

## Pipeline

1. **Frame 0** — EfficientSAM3 with prompts `helicopter` / `helipad`, seed two MixFormerV2-S trackers (shared ONNX session).
2. **Later frames** — track both; if a MixFormer score **&lt; 0.50**, re-detect **only the weak** object and re-seed that tracker.
3. **EMA** smooths boxes before state / drawing (`heli` α=0.35, `helipad` α=0.20).
4. **States** — raw candidate each frame; **published** state changes only with majority vote over 14 frames (default ≥10/14):
   - no helicopter → `EMPTY`
   - heli area (÷ helipad area) growing → `LANDING`
   - shrinking → `TAKING_OFF`
   - heli stationary + masks in contact → `LANDED`
   - stationary but not contacting → hold previous published state

## Layout

```text
Helipad_Detection/
├── configs/default.yaml
├── src/                 # detector, mixformer, smoothing, state machine, pipeline, CLI
├── weights/mixformer_v2_sim.onnx
├── data/videos/Helipad_Data/
├── app_efficientsam3.py            # optional Gradio UI
└── old_exp/                        # archived previous pipeline
```

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/main.py --config configs/default.yaml --device auto
python src/main.py --source path/to/video.mp4 --device auto
python src/main.py --health -v
```

Outputs: `outputs/*_annotated.mp4` and `outputs/detection_log_*.csv`.

Tunables: `configs/default.yaml` (`smoothing`, `state_machine.vote_*`, `tracking.redetect_*`).

Runtime note: create one `HelipadPipeline` per video/stream and run it on a single thread. The dual trackers share one ONNX Runtime session by design.
