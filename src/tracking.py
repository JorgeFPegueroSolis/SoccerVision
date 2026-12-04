"""
Step 1 of the pipeline: run YOLO + BoT-SORT on a video and build the tracking table.

For every tracked box we store:
    frame_id, track_id, class_id, x, y, w, h, conf, color_L, color_a, color_b

x, y = top-left corner of the box (pixels). color_* = median jersey color in LAB
(only for players; NaN for the ball). The colors are used later by teams.py.

Usage (from the project folder):
    python src/tracking.py data/clip.mp4
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

BALL_CLASS = 0      # class ids of weights/YOLOtracking.pt
PLAYER_CLASS = 1    # (players, referees and goalkeepers are all "player")


def jersey_color(frame, x1, y1, x2, y2):
    """Median LAB color of the jersey area of a player box, ignoring grass pixels.

    Returns (L, a, b) or (nan, nan, nan) if the crop is too small or all grass.
    """
    w, h = x2 - x1, y2 - y1
    # jersey only: rows 15%-50% of the box height, the middle 50% of the width
    cx1, cx2 = int(x1 + 0.25 * w), int(x1 + 0.75 * w)
    cy1, cy2 = int(y1 + 0.15 * h), int(y1 + 0.50 * h)
    H, W = frame.shape[:2]
    cx1, cy1 = max(cx1, 0), max(cy1, 0)
    cx2, cy2 = min(cx2, W), min(cy2, H)
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return np.nan, np.nan, np.nan

    crop = frame[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
    keep = ~grass
    if keep.sum() < 5:
        return np.nan, np.nan, np.nan

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep]          # (n_pixels, 3)
    L, a, b = np.median(lab, axis=0)
    return float(L), float(a), float(b)


def run_tracking(video_path, weights="weights/YOLOtracking.pt", tracker="weights/botsort.yaml", conf=0.25, imgsz=640, max_frames=None, progress=None):
    """Track a whole video. Returns (tracks DataFrame, meta dict).

    progress: optional function progress(done, total), e.g. to update a Streamlit bar.
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)

    rows = []
    frame_id = 0
    while frame_id < total:
        ok, frame = cap.read()
        if not ok:
            break

        r = model.track(frame, persist=True, tracker=tracker, conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.boxes is not None and r.boxes.id is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int)
            classes = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, cls, c in zip(xyxy, ids, classes, confs):
                if cls == PLAYER_CLASS:
                    L, a, b = jersey_color(frame, x1, y1, x2, y2)
                else:
                    L = a = b = np.nan
                rows.append((frame_id, tid, cls, x1, y1, x2 - x1, y2 - y1, c, L, a, b))

        frame_id += 1
        if progress:
            progress(frame_id, total)

    cap.release()
    df = pd.DataFrame(rows, columns=["frame_id", "track_id", "class_id", "x", "y", "w", "h", "conf", "color_L", "color_a", "color_b"])
    meta = {"video": os.path.basename(video_path), "fps": fps, "width": width,
            "height": height, "n_frames": frame_id}
    return df, meta


def save_run(df, meta, out_dir):
    """Save the table as tracks.parquet and the video info as meta.json."""
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(os.path.join(out_dir, "tracks.parquet"), index=False)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "data/clip.mp4"
    name = os.path.splitext(os.path.basename(video))[0]
    out_dir = os.path.join("data", "runs", name)

    def show(done, total):
        if done % 100 == 0 or done == total:
            print(f"\r{done}/{total} frames", end="", flush=True)

    df, meta = run_tracking(video, progress=show)
    save_run(df, meta, out_dir)
    print(f"\nSaved {len(df)} rows to {out_dir}")
    print(df.groupby("class_id").track_id.nunique().rename({BALL_CLASS: "ball tracks",
                                                            PLAYER_CLASS: "player tracks"}))
