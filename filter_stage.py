"""
Filter stage (multi-vehicle): one KF and one SIF per vehicle ID.
Gives each vehicle's filtered position, velocity and speed, plus distances between vehicles.
The annotated video now also draws a bounding box around every vehicle.

Install:  pip install numpy pandas matplotlib opencv-python
Run:      python filter_stage.py --video my_video.mp4 --scale 0.05
          python filter_stage.py --video my_video.mp4 --scale 0.05 --drop 20-25,60-65
          python filter_stage.py --video my_video.mp4 --calib 400,300,800,300,1000,700,200,700 --calib-size 7,30

Real-world units (choose ONE, otherwise results stay in pixels):
  --scale M          metres per pixel (e.g. a 3.5 m lane that is 70 px wide -> 0.05)
  --calib 8 numbers  4 image points (x,y) of a rectangle on the road, in order
                     top-left, top-right, bottom-right, bottom-left.
                     --calib-size W,L = that rectangle's real width and length in metres.
                     (more accurate: corrects for camera perspective)
Input:   tracks.csv with columns frame,id,x,y and (for boxes) w,h
Outputs: results.csv, distances.csv, filter_rmse.png, speed_plot.png, distance_plot.png,
         annotated_output.mp4 (if --video is given)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Tracker:
    """Constant-velocity model in pixels. state = [x, y, vx, vy] (vx, vy in px/frame)."""

    def __init__(self, kind, q, r, delta, beta=0.3):
        self.kind, self.delta, self.beta = kind, delta, beta
        self.A = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.C = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.Cp = np.linalg.pinv(self.C)
        self.Q, self.R = q * np.eye(4), r * np.eye(2)

    def init(self, z):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.eye(4) * 100.0

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):
        innov = z - self.C @ self.x
        if self.kind == "kf":
            S = self.C @ self.P @ self.C.T + self.R
            K = self.P @ self.C.T @ np.linalg.inv(S)
        else:  # SIF gain = C+ * diag(sat(|innovation| / delta))
            sat = np.diag(np.clip(np.abs(innov) / self.delta, 0, 1))
            K = self.Cp @ sat
            # Plain SIF never corrects velocity (C+ has zero rows there), so velocity stays 0.
            # Added velocity-correction term (alpha-beta style); set --beta 0 for plain SIF.
            K[2:, :] = self.beta * sat
        self.x = self.x + K @ innov
        I_KC = np.eye(4) - K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + K @ self.R @ K.T


class World:
    """Pixels -> metres. Without calibration everything stays in pixels."""

    def __init__(self, args):
        self.H, self.scale, self.unit = None, None, "px"
        if args.calib:
            import cv2
            src = np.array(args.calib.split(","), float).reshape(4, 2).astype(np.float32)
            w, l = map(float, args.calib_size.split(","))
            dst = np.array([[0, 0], [w, 0], [w, l], [0, l]], np.float32)
            self.H = cv2.getPerspectiveTransform(src, dst).astype(float)
            self.unit = "m"
        elif args.scale:
            self.scale, self.unit = args.scale, "m"

    def map(self, p):
        """p: (N, 2) pixel array -> (N, 2) world array (metres, or pixels if uncalibrated)."""
        p = np.asarray(p, float)
        if self.H is not None:
            q = np.c_[p, np.ones(len(p))] @ self.H.T
            return q[:, :2] / q[:, 2:3]
        return p * self.scale if self.scale else p


def parse_ranges(s):
    out = set()
    for part in filter(None, s.split(",")):
        a, b = part.split("-")
        out.update(range(int(a), int(b) + 1))
    return out


def build_frames(df):
    """frame -> (ids, xs, ys, ws, hs) as numpy arrays, built once (much faster than per-row pandas access)."""
    has_wh = "w" in df.columns and "h" in df.columns
    out = {}
    for f, g in df.groupby("frame"):
        out[int(f)] = (g["id"].to_numpy(int), g["x"].to_numpy(float), g["y"].to_numpy(float),
                       g["w"].to_numpy(float) if has_wh else None,
                       g["h"].to_numpy(float) if has_wh else None)
    return out


def run(kind, byframe, n_frames, dropped, args):
    """One filter per vehicle ID. Dropped frames: no measurements, predict only.
    A vehicle is forgotten after max_coast frames without a measurement.
    Box size (w, h) is remembered per vehicle so a box can be drawn even while coasting."""
    trk, missed, size = {}, {}, {}
    F, I, X, Y, VX, VY, E, BW, BH = ([] for _ in range(9))
    nan = float("nan")
    for f in range(n_frames):
        raw, sz = {}, {}
        fr = byframe.get(f)
        if fr is not None:
            ids, xs, ys, ws, hs = fr
            for k in range(len(ids)):
                tid = int(ids[k])
                raw[tid] = (xs[k], ys[k])
                if ws is not None:
                    sz[tid] = (ws[k], hs[k])
        use = {} if f in dropped else raw
        for tid in list(trk):
            trk[tid].predict()
            if tid in use:
                trk[tid].update(np.array(use[tid])); missed[tid] = 0
                if tid in sz:
                    size[tid] = sz[tid]
            else:
                missed[tid] += 1
                if missed[tid] > args.max_coast:
                    del trk[tid], missed[tid]
        for tid, z in use.items():
            if tid not in trk:
                trk[tid] = Tracker(kind, args.q, args.r, args.delta, args.beta)
                trk[tid].init(np.array(z)); missed[tid] = 0
                if tid in sz:
                    size[tid] = sz[tid]
        for tid, t in trk.items():
            if tid in raw:  # error vs the raw YOLO point
                e = float(np.hypot(t.x[0] - raw[tid][0], t.x[1] - raw[tid][1]))
            else:
                e = nan
            bw, bh = size.get(tid, (nan, nan))
            F.append(f); I.append(tid); X.append(t.x[0]); Y.append(t.x[1])
            VX.append(t.x[2]); VY.append(t.x[3]); E.append(e); BW.append(bw); BH.append(bh)
    return pd.DataFrame({"frame": F, "id": I, "x": X, "y": Y, "vx_px": VX, "vy_px": VY,
                         "err_px": E, "w": BW, "h": BH})


def add_world(res, world, fps):
    """Add world position, velocity vector and speed. Velocity = (W(p+v) - W(p)) * fps."""
    p = res[["x", "y"]].to_numpy(float)
    p2 = p + res[["vx_px", "vy_px"]].to_numpy(float)
    w1, w2 = world.map(p), world.map(p2)
    res["wx"], res["wy"] = w1[:, 0], w1[:, 1]
    res["vx"], res["vy"] = (w2[:, 0] - w1[:, 0]) * fps, (w2[:, 1] - w1[:, 1]) * fps
    res["speed"] = np.hypot(res.vx, res.vy)                      # m/s (or px/s)
    res["speed_kmh"] = res.speed * 3.6 if world.unit == "m" else np.nan
    return res


def distances(res):
    """Centre-to-centre ground distance between every pair of vehicles in each frame."""
    parts = []
    for f, g in res.groupby("frame"):
        if len(g) < 2:
            continue
        ids, X, Y = g["id"].to_numpy(int), g["wx"].to_numpy(), g["wy"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        parts.append(pd.DataFrame({"frame": f, "id_a": ids[i], "id_b": ids[j],
                                   "dist": np.hypot(X[i] - X[j], Y[i] - Y[j])}))
    if not parts:
        return pd.DataFrame(columns=["frame", "id_a", "id_b", "dist"])
    return pd.concat(parts, ignore_index=True)


_COLORS = {}


def id_color(tid):
    """A stable, distinct BGR colour per vehicle ID (cached)."""
    if tid not in _COLORS:
        rng = np.random.RandomState(int(tid) * 7919 % (2 ** 31))
        _COLORS[tid] = tuple(int(c) for c in rng.randint(60, 255, 3))
    return _COLORS[tid]


def nearest_pairs(dist):
    """frame -> list of (id, other_id, distance) lines to draw (each pair once, from the smaller id)."""
    out = {}
    for f, g in dist.groupby("frame"):
        best = {}
        for a, b, d in zip(g["id_a"].to_numpy(int), g["id_b"].to_numpy(int), g["dist"].to_numpy()):
            for me, other in ((a, b), (b, a)):
                if me not in best or d < best[me][1]:
                    best[me] = (other, d)
        out[int(f)] = [(me, o, d) for me, (o, d) in best.items() if me < o]
    return out


def annotate(args, res, dist, unit, fps):
    import cv2
    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter("annotated_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    by_f = dict(tuple(res.groupby("frame")))
    pairs = nearest_pairs(dist)
    colors = {int(t): id_color(t) for t in res["id"].unique()}
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = by_f.get(f)
        if g is not None:
            pos = {}
            for r in g.itertuples():
                tid, px, py = int(r.id), int(r.x), int(r.y)
                pos[tid] = (px, py)
                col = colors[tid]
                # box: (x, y) is the bottom-centre of the vehicle
                if not (np.isnan(r.w) or np.isnan(r.h)):
                    x1, y1 = int(px - r.w / 2), int(py - r.h)
                    x2, y2 = int(px + r.w / 2), py
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                    tx, ty = x1, max(y1 - 6, 12)
                else:
                    tx, ty = px - 30, py - 10
                txt = f"ID{tid} {r.speed_kmh:.0f} km/h" if unit == "m" else f"ID{tid} {r.speed:.0f} px/s"
                cv2.circle(img, (px, py), 4, (0, 0, 255), -1)
                cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            for tid, other, d in pairs.get(f, []):
                a, b = pos[tid], pos[other]
                cv2.line(img, a, b, (255, 200, 0), 1)
                cv2.putText(img, f"{d:.1f} {unit}", ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
        out.write(img)
        f += 1
    cap.release(); out.release()
    print("Saved annotated_output.mp4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tracks.csv")
    ap.add_argument("--video", help="original video (for fps and the annotated output)")
    ap.add_argument("--fps", type=float, help="override video fps")
    ap.add_argument("--scale", type=float, help="metres per pixel")
    ap.add_argument("--calib", help="8 numbers: x,y of 4 road points (TL,TR,BR,BL)")
    ap.add_argument("--calib-size", default="3.5,30", help="real width,length (m) of the calib rectangle")
    ap.add_argument("--drop", default="", help='frames with no measurement, e.g. "20-25,60-65"')
    ap.add_argument("--show-filter", choices=["kf", "sif"], default="sif", help="filter used for speed/distance outputs")
    ap.add_argument("--max-coast", type=int, default=15, help="frames a vehicle is predicted without detection")
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--r", type=float, default=4.0)
    ap.add_argument("--delta", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=0.3, help="SIF velocity-correction gain (0 = plain SIF)")
    args = ap.parse_args()

    fps = args.fps
    if fps is None and args.video:
        import cv2
        fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS)
    if not fps:
        fps = 30.0
        print("fps unknown, assuming 30 (use --video or --fps)")
    world = World(args)
    u = world.unit
    if u == "px":
        print("No --scale/--calib given: speeds and distances are in pixels, not real units.")

    df = pd.read_csv(args.csv)
    if "w" not in df.columns:
        print("tracks.csv has no w,h columns: re-run detection_stage.py to get boxes in the video.")
    n_frames = int(df.frame.max()) + 1
    byframe = build_frames(df)
    dropped = parse_ranges(args.drop)

    results = {}
    for kind in ("kf", "sif"):
        res = add_world(run(kind, byframe, n_frames, dropped, args), world, fps)
        results[kind] = res
        e = res.err_px.dropna()
        print(f"{kind.upper():4s} overall RMSE = {np.sqrt((e ** 2).mean()):.3f} px")
    print("\nRMSE per vehicle (px):")
    per = pd.DataFrame({k.upper(): np.sqrt((v.err_px ** 2).groupby(v.id).mean()) for k, v in results.items()})
    print(per.round(3).to_string())

    res = results[args.show_filter]
    dist = distances(res)
    res.to_csv("results.csv", index=False)
    dist.to_csv("distances.csv", index=False)

    last = res.sort_values("frame").groupby("id").tail(1)
    print(f"\nLatest {args.show_filter.upper()} state per vehicle:")
    cols = ["id", "frame", "vx", "vy", "speed"] + (["speed_kmh"] if u == "m" else [])
    print(last[cols].round(2).to_string(index=False))
    print(f"(velocity and speed in {u}/s)")

    # plots
    plt.figure(figsize=(9, 4))
    for kind, r in results.items():
        m = np.sqrt((r.err_px ** 2).groupby(r.frame).mean())
        plt.plot(m, label=f"{kind.upper()}")
    for i in sorted(dropped):
        plt.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.08)
    plt.xlabel("Frame"); plt.ylabel("RMS error over vehicles (px)"); plt.legend(); plt.tight_layout()
    plt.savefig("filter_rmse.png", dpi=150); plt.close()

    plt.figure(figsize=(9, 4))
    ycol = "speed_kmh" if u == "m" else "speed"
    for tid, g in res.groupby("id"):
        plt.plot(g.frame, g[ycol], label=f"ID {tid}")
    plt.xlabel("Frame"); plt.ylabel("Speed (km/h)" if u == "m" else "Speed (px/s)")
    plt.legend(ncol=2, fontsize=8); plt.tight_layout()
    plt.savefig("speed_plot.png", dpi=150); plt.close()

    if len(dist):
        plt.figure(figsize=(9, 4))
        for (a, b), g in dist.groupby(["id_a", "id_b"]):
            plt.plot(g.frame, g.dist, label=f"{a}-{b}")
        plt.xlabel("Frame"); plt.ylabel(f"Distance ({u})"); plt.legend(ncol=3, fontsize=7); plt.tight_layout()
        plt.savefig("distance_plot.png", dpi=150); plt.close()

    print("Saved results.csv, distances.csv, filter_rmse.png, speed_plot.png, distance_plot.png")
    if args.video:
        annotate(args, res, dist, u, fps)


if __name__ == "__main__":
    main()
