# lane-tracker
A simple lane detection pipeline using classical CV and a tiny CNN to transform images of a running track into binary masks and transmit steering commands to an autonomous vehcile.

# Lane Tracker

A real-time lane-detection and steering-control system for a small autonomous robot, built with OpenCV and PyTorch. It turns raw video into a clean bird's-eye lane mask, fits the lane boundaries, computes a PID steering command, and streams it to a Raspberry Pi. A small CNN scores the quality of every mask, and the system uses that score to **tune its own vision parameters** when conditions change.

<!-- TODO: replace with your own images / GIF -->
![Pipeline montage](docs/images/pipeline.png)

## Highlights

- **Configurable vision pipeline:** ROI crop, dehaze, auto-brightness, CLAHE, bird's-eye warp, and three combined masks (dark rejection, Sobel edges, bright regions) with connected-component filtering.
- **Robust lane fitting:** histogram + sliding-window search to acquire lanes, then fast polynomial tracking from the previous frame, with geometric validation and automatic re-acquisition.
- **Smooth steering control:** confidence-gated lane-center error, outlier rejection, low-pass filtering, and a tunable PID controller.
- **Learned mask-quality scoring:** a 3-layer CNN (about 6k parameters) classifies each mask as GOOD or BAD in real time.
- **CNN-guided auto-tuning:** when mask quality stays low, the system searches nearby parameter values and keeps the ones that improve the CNN score, inside safe bounds.
- **Live tuning and debugging tools:** OpenCV trackbars for every parameter, a stage-by-stage pipeline visualizer, and one-key montage export.
- **Robot link:** non-blocking TCP command channel to a Raspberry Pi at 20 Hz.

## How it works

```mermaid
flowchart LR
    A[Video frame] --> B["Preprocess<br/>ROI, dehaze, CLAHE,<br/>bird's-eye warp, masks"]
    B --> C[Binary lane mask]
    C --> D[MaskCNN<br/>quality score]
    C --> E["Lane finder<br/>sliding window / poly search"]
    E --> F[Smoothing +<br/>confidence score]
    F --> G["Center offset,<br/>filter, PID"]
    G --> H[TCP to Raspberry Pi]
    D -- "score low" --> I[Auto-tuner]
    I --> B
```

### 1. Image processing pipeline

| Stage | What it does |
|---|---|
| ROI crop | Discards the sky/horizon; keeps the road region |
| Dehaze | Contrast gain + brightness offset + gamma LUT |
| Auto-brightness | Scales the frame so its mean hits a target brightness |
| CLAHE | Local contrast enhancement on the LAB lightness channel |
| Bird's-eye warp | Perspective transform from 4 user-clicked calibration points |
| Dark-region rejection | Blurred, thresholded dark areas are removed |
| Sobel-X edges | Vertical-edge response, thresholded |
| Bright mask | Pixels brighter than the frame mean plus an offset |
| Combine + morphology | AND of the masks, then close / dilate / erode |
| Component filter | Drops blobs that are too small or too short to be lane markings |

### 2. Lane detection and tracking

- **Acquire:** a column histogram of the lower half of the mask finds the left and right lane bases, then 12 stacked windows follow each lane upward.
- **Track:** once confident, the system searches only a band around the previous 2nd-degree polynomial fit, which is much cheaper than a full search.
- **Validate:** fits are rejected if the lanes cross or come closer than a minimum width. After 3 consecutive rejections the tracker drops its fit and re-acquires from scratch.
- **Smooth:** a recency-weighted average over the last 8 accepted fits.
- **Confidence (0 to 1):** combines pixel support (40%), plausible lane width (30%), and correct left/right ordering (30%).

### 3. Steering control

1. Measure the lane center against the image center at a tunable look-ahead row (`y_look`).
2. Hold the previous error when confidence is low or when the error jumps implausibly.
3. Apply an exponential low-pass filter (0.2 new / 0.8 old).
4. Run a PID controller (`kp`, `ki`, `kd` tunable live) and clamp the output to [-1, 1].

### 4. Mask-quality CNN

`MaskCNN` takes a 128x128 binary mask and outputs a GOOD/BAD probability. It is trained with `BCEWithLogitsLoss` (class-weighted for imbalance) on a 70/15/15 train/validation/test split. The checkpoint with the best validation loss is kept.

![Training curves](docs/images/training_curves.png)

### 5. Auto-tuning

Every few frames the current mask is scored by the CNN. If quality stays below the threshold for several checks in a row, the tuner:

1. perturbs each tunable parameter a few percent up and down,
2. re-runs preprocessing on the recent low-scoring frames,
3. keeps any change that raises the mean CNN score,
4. stays inside `PARAM_BOUNDS` (with dynamic caps tied to the actual mask size), and
5. pushes the result back to the trackbars.

Control parameters (`y_look`, `kp`, `ki`, `kd`) are deliberately excluded, since mask quality says nothing about them.

## Repository layout

```
lane-tracker/
├── README.md
├── requirements.txt
├── lane_tracker.py        # vision pipeline, tracker, PID, auto-tuner, main loop
├── client.py              # TCP client for the Raspberry Pi
├── train_mask_cnn.py      # trains the mask-quality CNN, writes training graphs
├── best_mask_cnn.pth      # trained weights (about 25 KB)
├── docs/images/           # screenshots, pipeline montage, training curves
├── dataset/               # good/ and bad/ labelled masks (not committed, or a small sample)
├── Videos/                # input footage (not committed)
└── mask_samples/          # masks auto-saved while running (not committed)
```

## Getting started

### Install

```bash
git clone https://github.com/<you>/lane-tracker.git
cd lane-tracker
pip install -r requirements.txt
```

### Run

1. Put a video at `Videos/phonecamlong.mp4` (or change the path near the top of `lane_tracker.py`).
2. Start the tracker:
   ```bash
   python lane_tracker.py
   ```
3. **Calibrate:** click 4 points on the road in the first frame, in this order: **top-left, top-right, bottom-right, bottom-left**. These define the bird's-eye warp.
4. **Tune:** drag the sliders in the *Parameters* window until the *Mask* window shows clean lane lines. Press `s` to lock the parameters in.

### Controls

| Key | Action |
|---|---|
| `Space` | Pause / resume |
| `p` | Toggle live pipeline windows (every stage) |
| `c` | Save a labelled pipeline montage to `pipeline.png` |
| `s` | Save parameters and switch to run mode |
| `q` | Quit (in run mode it also writes `profiler.pstat`) |

Console commands (typed in the terminal): `steer <-1..1>`, `speed <0..255>`, `get_state`.

### Train your own mask-quality model

1. Run the tracker; every mask is saved to `mask_samples/`.
2. Sort the masks into `dataset/good/` and `dataset/bad/`.
3. Train:
   ```bash
   python train_mask_cnn.py
   ```
   This writes `best_mask_cnn.pth` and `training_curves.png`.

## Tunable parameters

All parameters have enforced limits (`PARAM_BOUNDS`) on the sliders, in the clamping logic, and in the auto-tuner.

| Parameter | Range | Purpose |
|---|---|---|
| `roi` | 0.30 to 0.75 | Fraction of the frame cropped off the top |
| `brightness` | 60 to 220 | Target mean brightness |
| `dehaze_alpha` / `beta` / `gamma` | 0.5 to 3.0 / -50 to 0 / 0.4 to 2.0 | Contrast, offset, gamma |
| `clahe_clip` | 1.0 to 8.0 | Local contrast limit |
| `dark_offset`, `dark_kernel` | 5 to 60, 3 to 21 (odd) | Dark-region rejection |
| `sobel_thresh` | 5 to 150 | Edge threshold |
| `bright_offset` | 5 to 80 | Bright-mask threshold above the mean |
| `cc_min_area`, `cc_min_h` | 100 to 5000 px, 10 to 150 px | Component size filters |
| `dilate_iter`, `erode_iter` | 1 to 8 | Morphology strength |
| `y_look` | 0 to mask height | Look-ahead row for steering error |
| `kp`, `ki`, `kd` | 0 to 2.0, 0 to 0.4, 0 to 1.5 | PID gains |

## Robot interface

Commands are newline-free JSON messages sent over TCP to the Raspberry Pi through a background sender thread and a small bounded queue, so a slow network never stalls the vision loop. If the queue is full, frames are dropped rather than blocked.

```json
{"type": "command", "cmd": "set_lane_error", "value": -12.5}
{"type": "command", "cmd": "set_steering",   "value": 0.18}
{"type": "command", "cmd": "set_speed",      "value": 120}
```

Lane error and steering are sent at 20 Hz.

## Results

<!-- TODO: fill in with your real numbers -->

| Metric | Value |
|---|---|
| Mask-quality CNN test accuracy | _TODO_ |
| Pipeline throughput (resolution, hardware) | _TODO_ FPS |
| Test footage | _TODO_ |

## Limitations and future work

- Input is currently a recorded video file; live camera capture is a small change to the `cv2.VideoCapture` source.
- The warp needs manual 4-point calibration per camera setup.
- The pipeline is classical-CV based, so very different lighting or road surfaces may need re-tuning (the auto-tuner helps, but it is local search, not a global one).
- Ideas: curvature-aware speed control, automatic calibration, ONNX/TensorRT export for the CNN, and logging real-world driving results.

## Tech stack

Python, OpenCV, NumPy, PyTorch, Matplotlib, Raspberry Pi (TCP/JSON).

## License

<!-- TODO: choose one (MIT is common for portfolio projects) -->
