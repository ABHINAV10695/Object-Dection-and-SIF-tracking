"""
Detection stage, tuned for YOLO26 nano: detection + tracking -> tracks.csv (+ output.mp4)

Install: pip install -U ultralytics opencv-python pandas
Run:     python detection_stage.py --video my_video.mp4
         python detection_stage.py --video my_video.mp4 --no-preview     (fastest: CSV only)
         python detection_stage.py --video my_video.mp4 --imgsz 640      (faster, less accurate)

tracks.csv columns: frame (0-based), id, x, y, w, h, cls, conf
x, y = bottom-centre of the box (where the vehicle touches the road); w, h = box size.

Speed/accuracy choices for yolo26n:
  - Ultralytics reads the video itself in stream mode (no per-frame Python overhead)
  - GPU is used automatically with FP16 if CUDA is available, otherwise CPU
  - imgsz 960 keeps small, distant vehicles visible; the nano model is still fast at this size
    (use 640 if you need more speed; the nano model gets less accurate on small objects below that)
  - lower conf + ByteTrack second-stage matching recovers weak detections of a small model
  - longer track buffer keeps IDs through short occlusions
  - only vehicle/person classes, tiny boxes dropped
"""
import argparse
import time

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

# COCO class ids: person 0, bicycle 1, car 2, motorcycle 3, bus 5, truck 7
DEFAULT_CLASSES = "0,1,2,3,5,7"

TRACKER_YAML = """tracker_type: bytetrack
track_high_thresh: 0.30
track_low_thresh: 0.08
new_track_thresh: 0.35
track_buffer: 60
match_thresh: 0.85
fuse_score: True
"""

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="my_video.mp4")
ap.add_argument("--model", default="yolo26n.pt")
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--conf", type=float, default=0.20)
ap.add_argument("--iou", type=float, default=0.6)
ap.add_argument("--min-area", type=float, default=150, help="drop boxes smaller than this (px^2)")
ap.add_argument("--classes", default=DEFAULT_CLASSES, help="COCO class ids, comma separated")
ap.add_argument("--no-preview", action="store_true", help="skip writing output.mp4 (faster)")
ap.add_argument("--out", default="output.mp4")
ap.add_argument("--csv", default="tracks.csv")
args = ap.parse_args()

if args.out == args.video or args.csv == args.video:
    raise SystemExit("Output name equals the input video: refusing to overwrite it.")

with open("tracker_cfg.yaml", "w") as fh:
    fh.write(TRACKER_YAML)

use_cuda = torch.cuda.is_available()
device = 0 if use_cuda else "cpu"
print(f"Device: {'GPU (FP16)' if use_cuda else 'CPU'} | model {args.model} | imgsz {args.imgsz}")

cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
cap.release()

model = YOLO(args.model)
stream = model.track(source=args.video, stream=True, persist=True, tracker="tracker_cfg.yaml",
                     imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                     classes=[int(c) for c in args.classes.split(",") if c != ""],
                     device=device, half=use_cuda, verbose=False)

writer, rows, t0 = None, [], time.time()
for f, r in enumerate(stream):
    frame = r.orig_img
    if not args.no_preview and writer is None:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    b = r.boxes
    if b is not None and b.id is not None and len(b):
        xyxy = b.xyxy.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int)
        cls = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        for (x1, y1, x2, y2), tid, c, cf in zip(xyxy, ids, cls, conf):
            bw, bh = float(x2 - x1), float(y2 - y1)
            if bw * bh < args.min_area:
                continue
            name = model.names[c]
            rows.append((f, int(tid), float((x1 + x2) / 2), float(y2), bw, bh, name, float(cf)))
            if writer is not None:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ID{tid} {cf:.2f}", (int(x1), max(int(y1) - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if writer is not None:
        writer.write(frame)

    if (f + 1) % 50 == 0:
        el = time.time() - t0
        speed = (f + 1) / el
        eta = f" | ETA {(total - f - 1) / speed / 60:.1f} min" if total else ""
        print(f"frame {f + 1}/{total or '?'} | {speed:.1f} fps{eta}", flush=True)

if writer is not None:
    writer.release()
pd.DataFrame(rows, columns=["frame", "id", "x", "y", "w", "h", "cls", "conf"]).to_csv(args.csv, index=False)
print(f"Saved {args.csv} ({len(rows)} detections, {f + 1} frames)" + ("" if args.no_preview else f" and {args.out}"))
