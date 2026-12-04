"""
Step 2 of the pipeline: split player tracks into two teams by jersey color.

1. One color per track: the median of its per-frame jersey colors (from tracking.py).
2. KMeans with k=2 on the track colors -> team 0 and team 1.
3. Tracks whose color is far from both team colors (referees, linesmen, goalkeepers)
   -> team -1 ("other").

Adds a "team" column to the tracking table: 0, 1, or -1 (other, and the ball).

Usage (from the project folder):
    python src/teams.py data/runs/clip            # adds teams to tracks.parquet
    python src/teams.py data/runs/clip data/clip.mp4  # also writes a check video
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from tracking import PLAYER_CLASS

COLOR_COLS = ["color_L", "color_a", "color_b"]


def track_colors(df, l_weight=0.5):
    """One row per player track: median LAB color and number of frames.

    l_weight scales brightness (L) down so shadows matter less than the actual color,
    while white vs. black kits can still be told apart.
    """
    players = df[(df.class_id == PLAYER_CLASS)].dropna(subset=COLOR_COLS)
    per_track = players.groupby("track_id").agg(
        L=("color_L", "median"), a=("color_a", "median"), b=("color_b", "median"),
        n_frames=("frame_id", "size"))
    per_track["L_w"] = per_track.L * l_weight
    return per_track


def assign_teams(df, min_frames=10, outlier_factor=2.5, l_weight=0.5, seed=0):
    """Returns (df with a 'team' column, info dict).

    min_frames: only tracks seen in at least this many frames are used to FIT the clusters
                (short tracks are noisy); all tracks are then assigned.
    outlier_factor: a track is "other" (-1) if its distance to the nearest team color is
                    more than outlier_factor x the typical distance of the fitted tracks.
    """
    tracks = track_colors(df, l_weight)
    feats = tracks[["L_w", "a", "b"]].to_numpy()
    fit_mask = (tracks.n_frames >= min_frames).to_numpy()
    if fit_mask.sum() < 2:                      # very short video: use everything
        fit_mask[:] = True

    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(feats[fit_mask])

    # Make the labels repeatable: team 0 = the lighter kit
    order = np.argsort(-km.cluster_centers_[:, 0])
    centers = km.cluster_centers_[order]

    dist = np.linalg.norm(feats[:, None, :] - centers[None, :, :], axis=2)   # (tracks, 2)
    label = dist.argmin(axis=1)
    nearest = dist.min(axis=1)
    typical = max(np.median(nearest[fit_mask]), 3.0)    # floor avoids a zero threshold
    label[nearest > outlier_factor * typical] = -1
    tracks["team"] = label

    out = df.copy()
    out["team"] = out.track_id.map(tracks.team).fillna(-1).astype(int)
    out.loc[out.class_id != PLAYER_CLASS, "team"] = -1

    info = {
        "team_colors_bgr": [lab_to_bgr(c[0] / l_weight, c[1], c[2]) for c in centers],
        "tracks_per_team": {int(k): int(v) for k, v in tracks.team.value_counts().items()},
        "threshold": float(outlier_factor * typical),
    }
    return out, info


def lab_to_bgr(L, a, b):
    """OpenCV 8-bit LAB -> BGR tuple, for drawing the team colors."""
    lab = np.uint8([[[np.clip(L, 0, 255), np.clip(a, 0, 255), np.clip(b, 0, 255)]]])
    return tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])


def draw_teams(frame, frame_rows, info):
    """Draw boxes colored by team on one frame (team -1 in magenta, ball in yellow)."""
    for r in frame_rows.itertuples():
        p1, p2 = (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h))
        if r.class_id != PLAYER_CLASS:
            color, label = (0, 255, 255), "ball"
        elif r.team == -1:
            color, label = (255, 0, 255), f"{r.track_id} other"
        else:
            color, label = info["team_colors_bgr"][r.team], f"{r.track_id} T{r.team}"
        cv2.rectangle(frame, p1, p2, (0, 0, 0), 4)      # black outline so light kits stay visible
        cv2.rectangle(frame, p1, p2, color, 2)
        cv2.putText(frame, label, (p1[0], p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)
    return frame


def write_check_video(video_path, df, info, out_path, max_seconds=20):
    """Short video with team-colored boxes, to check the clustering by eye."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    by_frame = dict(tuple(df.groupby("frame_id")))
    for i in range(int(max_seconds * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        if i in by_frame:
            draw_teams(frame, by_frame[i], info)
        out.write(frame)
    cap.release()
    out.release()


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/runs/clip"
    df = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    df, info = assign_teams(df)
    df.to_parquet(os.path.join(run_dir, "tracks.parquet"), index=False)
    with open(os.path.join(run_dir, "teams.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("Tracks per team (-1 = other):", info["tracks_per_team"])
    print("Team colors (BGR):", info["team_colors_bgr"])

    if len(sys.argv) > 2:
        check = os.path.join(run_dir, "teams_check.mp4")
        write_check_video(sys.argv[2], df, info, check)
        print("Check video:", check)
