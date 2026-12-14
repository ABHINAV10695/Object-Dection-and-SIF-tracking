# Vehicle Detection, Tracking, Speed and Distance Estimation

A two-stage pipeline that takes a traffic video and produces, for every vehicle:

- a stable **ID** (tracking across frames),
- a smoothed **position** and **velocity**,
- an estimated **speed** (km/h),
- the **distance** to every other vehicle,
- an **annotated video** with boxes, IDs, speeds and distance lines.

Detection and tracking use **YOLO26 (nano)** with ByteTrack. Smoothing uses a **Kalman Filter (KF)** and a **Saturation Innovation Filter (SIF)** running side by side so their accuracy can be compared.

---

## Table of contents

1. [How it works](#1-how-it-works)
2. [Project structure](#2-project-structure)
3. [Requirements and installation](#3-requirements-and-installation)
4. [Quick start](#4-quick-start)
5. [Stage 1: `detection_stage.py`](#5-stage-1-detection_stagepy)
6. [Stage 2: `filter_stage.py`](#6-stage-2-filter_stagepy)
7. [Calibration: getting real meters](#7-calibration-getting-real-meters)
8. [Data formats](#8-data-formats)
9. [Outputs](#9-outputs)
10. [Tuning guide](#10-tuning-guide)
11. [Testing the filter with dropped frames](#11-testing-the-filter-with-dropped-frames)
12. [Troubleshooting](#12-troubleshooting)
13. [Accuracy and limitations](#13-accuracy-and-limitations)
14. [Extending to a live camera](#14-extending-to-a-live-camera)

---

## 1. How it works

```
 my_video.mp4
      |
      v
+---------------------+     tracks.csv      +----------------------+
|  detection_stage.py | ------------------> |   filter_stage.py    |
|  YOLO26n + ByteTrack|  frame,id,x,y,w,h   |  KF + SIF per vehicle |
+---------------------+                     +----------------------+
      |                                                |
      v                                                v
  output.mp4 (raw boxes)       results.csv, distances.csv, 3 plots,
                               annotated_output.mp4
```

**Stage 1 (detection)** runs YOLO26 on every frame, tracks objects with ByteTrack so each keeps the same ID, and saves each object's **ground-contact point** (bottom-centre of its box) and box size to `tracks.csv`.

**Stage 2 (filter)** reads `tracks.csv`. YOLO's points jitter from frame to frame, so one filter per vehicle smooths them and estimates velocity. Pixel positions are converted to metres (scale or perspective calibration), then speed and pairwise distances are computed.

Why the bottom-centre point? It is where the vehicle touches the road. The calibration maps points *on the road surface*, so using the box centre or top would give distances that are wrong by an amount that grows with vehicle height.

---

## 2. Project structure

```
S8 PROJECT/
|-- detection_stage.py     Stage 1: detect + track, writes tracks.csv
|-- filter_stage.py        Stage 2: filter, speed, distance, annotated video
|-- my_video.mp4           Your input video (never overwritten by the scripts)
|-- tracks.csv             Created by stage 1
|-- tracker_cfg.yaml       Created by stage 1 (ByteTrack settings)
|-- output.mp4             Created by stage 1 (raw detections preview)
|-- results.csv            Created by stage 2
|-- distances.csv          Created by stage 2
|-- filter_rmse.png        Created by stage 2
|-- speed_plot.png         Created by stage 2
|-- distance_plot.png      Created by stage 2
|-- annotated_output.mp4   Created by stage 2
`-- yolo26n.pt             Model weights, downloaded automatically on first run
```

---

## 3. Requirements and installation

- Python 3.9 or newer
- Windows, Linux or macOS
- Optional: NVIDIA GPU with CUDA for much faster detection (the code uses it automatically)

```bash
pip install -U ultralytics opencv-python pandas numpy matplotlib
```

`ultralytics` must be a recent version, because older releases do not include YOLO26. The first run downloads `yolo26n.pt` (about 5 MB) automatically.

---

## 4. Quick start

Open a terminal in the project folder and run the two stages **in this order**:

```bash
python detection_stage.py --video my_video.mp4
python filter_stage.py --video my_video.mp4 --scale 0.05
```

Stage 2 reads the `tracks.csv` that stage 1 wrote, so stage 1 must finish first.

Run both from the terminal (not the editor's play button), because the play button cannot pass options such as `--video`.

---

## 5. Stage 1: `detection_stage.py`

Detects and tracks vehicles and people, then saves `tracks.csv` and an optional preview video.

### Usage

```bash
python detection_stage.py --video my_video.mp4
python detection_stage.py --video my_video.mp4 --no-preview
python detection_stage.py --video my_video.mp4 --imgsz 640
python detection_stage.py --video my_video.mp4 --model yolo26s.pt --imgsz 1280
```

### Options

| Option | Default | Meaning |
|---|---|---|
| `--video` | `my_video.mp4` | Input video |
| `--model` | `yolo26n.pt` | Model weights. Larger = more accurate but slower (`yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt`) |
| `--imgsz` | `960` | Input resolution. Higher finds smaller or farther vehicles but is slower |
| `--conf` | `0.20` | Minimum confidence to keep a detection |
| `--iou` | `0.6` | Overlap threshold for removing duplicate boxes |
| `--min-area` | `150` | Drop boxes smaller than this many pixels squared (removes noise) |
| `--classes` | `0,1,2,3,5,7` | COCO class IDs to track |
| `--no-preview` | off | Skip writing `output.mp4` (faster; stage 2 only needs the CSV) |
| `--out` | `output.mp4` | Preview video filename |
| `--csv` | `tracks.csv` | Detections filename |

COCO class IDs used by default: `0` person, `1` bicycle, `2` car, `3` motorcycle, `5` bus, `7` truck.

### What the script does

1. Chooses GPU (FP16) if CUDA is available, otherwise CPU.
2. Writes `tracker_cfg.yaml` with the ByteTrack settings (low thresholds to recover weak detections, a 60-frame buffer to keep IDs through short occlusions).
3. Streams the video through `model.track(...)` so each object keeps a persistent ID.
4. For each box, stores the bottom-centre point `(x, y)`, the box size `(w, h)`, class name and confidence.
5. Prints progress every 50 frames with speed (fps) and estimated time remaining.
6. Refuses to run if the output filename equals the input video, so your original video cannot be overwritten.

---

## 6. Stage 2: `filter_stage.py`

Smooths the detections, converts pixels to metres, computes speed and distances, and renders the annotated video.

### Usage

```bash
# Using a simple scale (metres per pixel)
python filter_stage.py --video my_video.mp4 --scale 0.05

# Using a perspective calibration (more accurate)
python filter_stage.py --video my_video.mp4 --calib 400,300,800,300,1000,700,200,700 --calib-size 7,30

# Test robustness by hiding detections in some frames
python filter_stage.py --video my_video.mp4 --scale 0.05 --drop 20-25,60-65
```

### Options

| Option | Default | Meaning |
|---|---|---|
| `--csv` | `tracks.csv` | Input detections |
| `--video` | none | Original video. Gives the fps and enables `annotated_output.mp4` |
| `--fps` | from video | Override the frame rate |
| `--scale` | none | Metres per pixel (simple calibration) |
| `--calib` | none | 8 numbers: x,y of 4 road points (see section 7) |
| `--calib-size` | `3.5,30` | Real width,length in metres of the calibration rectangle |
| `--drop` | none | Frame ranges with no measurements, e.g. `20-25,60-65` |
| `--show-filter` | `sif` | Which filter (`kf` or `sif`) feeds the speed/distance outputs |
| `--max-coast` | `15` | Frames a vehicle is predicted without a detection before it is forgotten |
| `--q` | `1.0` | Process noise: how much real motion may change between frames |
| `--r` | `4.0` | Measurement noise: how jittery the detections are |
| `--delta` | `10.0` | SIF saturation width (pixels) |
| `--beta` | `0.3` | SIF velocity-correction gain (`0` = plain SIF) |

If neither `--scale` nor `--calib` is given, results stay in **pixels** (px and px/s). If both are given, `--calib` is used.

### The filters

Both filters use a **constant-velocity model**. The state is `[x, y, vx, vy]` in pixels and pixels per frame.

- **Predict:** move each vehicle forward by its velocity.
- **Update:** correct the prediction with the new detection.

**Kalman Filter (KF)** picks the correction automatically by weighing how noisy the detections are (`r`) against how much the motion can change (`q`).

**Saturation Innovation Filter (SIF)** scales its correction by the size of the error: small errors are smoothed gently, large errors are trusted fully, up to the limit set by `delta`. Plain SIF never corrects velocity, so this version adds an alpha-beta style velocity term controlled by `--beta`.

The script runs **both** filters and prints each one's RMSE (root-mean-square error against the raw detections, lower is better), overall and per vehicle. `--show-filter` chooses which one produces the final speeds and distances.

### Speed and distance

- **Speed:** the filtered velocity is converted to metres, multiplied by fps to get m/s, then by 3.6 to get km/h.
- **Distance:** straight-line ground distance between the world positions of every pair of vehicles in each frame.

---

## 7. Calibration: getting real meters

Pixels are not real distances, so you must tell the script the real-world scale. Pick one method.

### Option A: `--scale` (quick, approximate)

Metres per pixel. Example: a 3.5 m wide lane that measures 70 px across gives `3.5 / 70 = 0.05`.

This assumes the whole scene has one constant scale, which is only roughly true. Distant objects look smaller, so errors grow with depth.

### Option B: `--calib` (recommended)

Corrects for camera perspective using a real rectangle on the road.

1. Find a rectangle on the road whose real width and length you know (lane width plus a marked or measured length).
2. Find its four corners in the image, in pixels. Open a frame in any image viewer that shows pixel coordinates.
3. Give them in this order: **top-left, top-right, bottom-right, bottom-left**.
4. Give the real size with `--calib-size WIDTH,LENGTH` in metres.

```bash
python filter_stage.py --video my_video.mp4 \
  --calib 400,300,800,300,1000,700,200,700 --calib-size 7,30
```

Tips:
- Use as large a rectangle as you can, covering the area where vehicles drive.
- The four points must lie **on the road surface**, not on tall objects.
- The camera must not move between calibration and recording. If it moves, redo the calibration.
- Validate it: compare a measured speed or distance with a known value (for example a car driven past at a known speed).

---

## 8. Data formats

### `tracks.csv` (stage 1 output, stage 2 input)

| Column | Meaning |
|---|---|
| `frame` | Frame number, starting at 0 |
| `id` | Tracker ID, stays the same for a vehicle across frames |
| `x`, `y` | Bottom-centre of the box in pixels |
| `w`, `h` | Box width and height in pixels |
| `cls` | Class name (car, truck, person ...) |
| `conf` | Detection confidence |

Stage 2 needs at least `frame, id, x, y`. Without `w, h` it still works but the annotated video has no boxes.

### `results.csv` (per vehicle per frame)

| Column | Meaning |
|---|---|
| `frame`, `id` | Frame and vehicle |
| `x`, `y` | Filtered position (pixels) |
| `vx_px`, `vy_px` | Filtered velocity (pixels per frame) |
| `err_px` | Distance between filtered and raw detection (empty if not detected that frame) |
| `w`, `h` | Last known box size |
| `wx`, `wy` | World position (metres, or pixels if uncalibrated) |
| `vx`, `vy` | World velocity (m/s, or px/s) |
| `speed` | Speed in m/s (or px/s) |
| `speed_kmh` | Speed in km/h (only when calibrated) |

### `distances.csv`

| Column | Meaning |
|---|---|
| `frame` | Frame number |
| `id_a`, `id_b` | The two vehicles |
| `dist` | Ground distance between them (metres, or pixels if uncalibrated) |

---

## 9. Outputs

| File | Created by | Contents |
|---|---|---|
| `tracks.csv` | stage 1 | Raw tracked detections |
| `output.mp4` | stage 1 | Video with raw detection boxes (skipped with `--no-preview`) |
| `results.csv` | stage 2 | Filtered position, velocity, speed per vehicle per frame |
| `distances.csv` | stage 2 | Pairwise distances per frame |
| `filter_rmse.png` | stage 2 | KF vs SIF error over time (dropped frames shaded red) |
| `speed_plot.png` | stage 2 | Speed of each vehicle over time |
| `distance_plot.png` | stage 2 | Distance for each vehicle pair over time |
| `annotated_output.mp4` | stage 2 | Video with colour-coded boxes, IDs, speeds and nearest-neighbour distance lines |

In `annotated_output.mp4`, each vehicle has a box in its own colour, a red dot at its ground point, and a label such as `ID3 42 km/h`. A thin blue line joins each vehicle to its nearest neighbour, labelled with the distance.

Output filenames are fixed, so re-running overwrites the previous results.

---

## 10. Tuning guide

### Detection accuracy

| Problem | What to try |
|---|---|
| Distant or small vehicles missed | Raise `--imgsz` (1280), lower `--conf` (0.15), try `yolo26s.pt` or larger |
| False detections | Raise `--conf` (0.3 to 0.4), raise `--min-area` |
| Vehicle IDs keep changing | Increase `track_buffer` in the `TRACKER_YAML` text inside `detection_stage.py`, or use a larger model |
| Too slow | `--no-preview`, lower `--imgsz` (640), use a GPU |
| Unwanted classes | Change `--classes`, for example `2,5,7` for car, bus, truck only |

### Filter smoothness

| Symptom | Adjustment |
|---|---|
| Speed jumps around | Raise `--r` or lower `--q` (smoother, slower to react) |
| Filter lags behind fast changes | Lower `--r` or raise `--q` |
| SIF too jumpy | Raise `--delta` |
| SIF velocity noisy | Lower `--beta` |
| Vehicles vanish during gaps in detection | Raise `--max-coast` |

---

## 11. Testing the filter with dropped frames

`--drop` pretends that YOLO saw nothing in the given frames, so the filters must predict the vehicle positions on their own.

```bash
python filter_stage.py --video my_video.mp4 --scale 0.05 --drop 20-25,60-65
```

Open `filter_rmse.png`: the shaded red bands show the dropped frames. A better filter shows a smaller error rise there and recovers quickly afterwards. Vehicles coasting longer than `--max-coast` frames are forgotten.

---

## 12. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `filter_stage.py` downloads a model or prints `Saved: my_video.mp4` | The file has the wrong contents (an old detection script). Replace it with the real filter stage, which begins with `Filter stage (multi-vehicle)` |
| `my_video.mp4` is empty or corrupted | An old script wrote over it. Copy the original video back |
| `FileNotFoundError: tracks.csv` | Run `detection_stage.py` first, from the same folder |
| `Refusing to overwrite it` | Your `--out` or `--csv` name equals the input video. Use different names |
| Looks stuck after the model download | It is processing frames silently on CPU. Watch for the progress lines, or use `--no-preview --imgsz 640` |
| Speeds in `px/s` | You gave neither `--scale` nor `--calib` |
| Speeds look wrong | Calibration is off. Re-measure, and check that `fps` is read correctly (use `--fps` to override) |
| No boxes in `annotated_output.mp4` | `tracks.csv` has no `w,h`. Re-run stage 1 |
| `No module named ultralytics` | `pip install -U ultralytics` |
| YOLO26 not found | Upgrade: `pip install -U ultralytics` |
| Slow on CPU | Use `yolo26n.pt`, `--imgsz 640`, `--no-preview`, or run on a GPU |

---

## 13. Accuracy and limitations

- **Single camera, flat road:** Real-world coordinates are valid only for points on the road plane that you calibrated. Hills, ramps and overpasses break this.
- **Calibration quality sets everything:** A rough scale gives rough speeds. Use `--calib` and verify against a known speed.
- **Constant-velocity assumption:** Hard braking, sharp turns and sudden acceleration are smoothed over and appear with a small delay.
- **Frame rate:** Speeds use the video's fps. If the video was recorded at a variable frame rate, results can be off.
- **Occlusion and ID switches:** Crowded scenes can still cause a vehicle's ID to change, which resets its filter and speed estimate.
- **Weather and light:** Night, glare and rain reduce detection quality.
- **Nano model:** `yolo26n.pt` is fast but less accurate than larger models, especially for small objects.
- **Distances are centre-to-centre** on the ground, not bumper-to-bumper.
- **Privacy:** Recording people and vehicles on public roads can carry legal requirements depending on your location.

---

## 14. Extending to a live camera

The current design is offline: stage 1 finishes before stage 2 starts. For live monitoring:

- Replace the video file with a webcam index or an RTSP/IP camera stream.
- Run detection, tracking and filtering **frame by frame in one loop**, instead of through `tracks.csv`.
- Use real **timestamps** instead of a fixed fps, so lag does not distort speeds.
- Drop old frames if processing falls behind, so the display stays current.
- Calibrate once with the camera fixed on a rigid mount.
- Show results in a live window or a small web dashboard, and add alerts (for example a speed limit or minimum distance).
- Use a GPU or an edge device such as an NVIDIA Jetson for real-time speed.

---

## Summary of commands

```bash
# install
pip install -U ultralytics opencv-python pandas numpy matplotlib

# stage 1: detection and tracking
python detection_stage.py --video my_video.mp4

# stage 2: filtering, speed, distance, annotated video
python filter_stage.py --video my_video.mp4 --scale 0.05
```