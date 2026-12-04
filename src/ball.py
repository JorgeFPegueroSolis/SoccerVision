"""
Ball trajectory: one ball position per frame, gaps filled, plus ball heatmap and path.

1. Pick one ball per frame. The detector can return several "balls" (or none);
   we keep the one closest to where the ball was last seen, or the most confident one.
2. Drop impossible jumps (faster than max_speed m/s) - those are false detections.
3. Fill short gaps (up to max_gap_s seconds) by straight-line interpolation.
   Longer gaps stay empty: the ball was out of view and we don't guess.
4. Light smoothing to remove jitter.

Note: the homography maps the ground. A ball in the air is drawn where its image
position meets the ground, so high balls look further away than they are.

Usage (from the project folder):
    python src/ball.py data/runs/clip
    -> data/runs/clip/ball.parquet, ball_heatmap.png, ball_path.png
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

from heatmap import points_heatmap
from pitch import draw_pitch, to_px

BALL_CLASS = 0


def pick_ball_per_frame(df, n_frames, fps, max_speed=40.0, reset_after_s=1.0):
    """One ball position per frame (NaN if none). Returns DataFrame indexed by frame_id."""
    balls = df[(df.class_id == BALL_CLASS)].dropna(subset=["pitch_x", "pitch_y"])
    by_frame = {f: g[["pitch_x", "pitch_y", "conf"]].to_numpy() for f, g in balls.groupby("frame_id")}

    xs, ys = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    last, last_f, rejected = None, None, 0
    for f in range(n_frames):
        cands = by_frame.get(f)
        if cands is None:
            continue
        if last is None:
            best = cands[cands[:, 2].argmax()]                  # most confident
        else:
            d = np.hypot(cands[:, 0] - last[0], cands[:, 1] - last[1])
            best = cands[d.argmin()]                             # closest to last position
            reach = max_speed * (f - last_f) / fps + 2.0          # meters it could have moved
            if d.min() > reach:
                rejected += 1
                if rejected < reset_after_s * fps:               # probably a false detection
                    continue
                best = cands[cands[:, 2].argmax()]               # lost it for too long: restart
        xs[f], ys[f] = best[0], best[1]
        last, last_f, rejected = best, f, 0

    out = pd.DataFrame({"ball_x": xs, "ball_y": ys}, index=pd.RangeIndex(n_frames, name="frame_id"))
    out["detected"] = out.ball_x.notna()
    return out


def fill_gaps(ball, max_gap):
    """Linear interpolation inside gaps of at most `max_gap` frames; longer gaps stay NaN."""
    ball = ball.copy()
    missing = ball.ball_x.isna()
    gap_id = (missing != missing.shift()).cumsum()               # numbers each run of NaN / values
    gap_len = missing.groupby(gap_id).transform("sum")
    fillable = missing & (gap_len <= max_gap)

    interp = ball[["ball_x", "ball_y"]].interpolate(limit_area="inside")
    ball.loc[fillable, ["ball_x", "ball_y"]] = interp.loc[fillable]
    ball["interpolated"] = fillable & ball.ball_x.notna()
    return ball


def smooth(ball, window=5):
    """Centered moving average; frames without a position stay NaN."""
    ball = ball.copy()
    has = ball.ball_x.notna()
    for c in ("ball_x", "ball_y"):
        ball[c] = ball[c].rolling(window, center=True, min_periods=1).mean().where(has)
    return ball


def ball_trajectory(df, n_frames, fps, max_gap_s=1.0, max_speed=40.0, smooth_window=5):
    """Full pipeline -> DataFrame: frame_id, t, ball_x, ball_y, detected, interpolated."""
    ball = pick_ball_per_frame(df, n_frames, fps, max_speed)
    ball = fill_gaps(ball, max_gap=int(max_gap_s * fps))
    ball = smooth(ball, smooth_window)
    ball.insert(0, "t", ball.index / fps)
    return ball.reset_index()


def ball_heatmap(ball, scale=10, margin=5, blur_m=2.0):
    return points_heatmap(ball[["ball_x", "ball_y"]], scale, margin, blur_m)


def ball_path(ball, start_s=None, end_s=None, scale=10, margin=5):
    """Ball path on the pitch. Detected stretches in yellow, filled gaps in grey.
    start_s / end_s limit it to a time window (a whole match is unreadable)."""
    img = draw_pitch(scale, margin)
    b = ball
    if start_s is not None:
        b = b[b.t >= start_s]
    if end_s is not None:
        b = b[b.t <= end_s]

    prev = None
    for r in b.itertuples():
        if np.isnan(r.ball_x):
            prev = None
            continue
        p = to_px(r.ball_x, r.ball_y, scale, margin)
        if prev is not None:
            color, thick = ((140, 140, 140), 1) if r.interpolated else ((0, 220, 255), 2)
            cv2.line(img, prev, p, color, thick, cv2.LINE_AA)
        prev = p

    valid = b.dropna(subset=["ball_x"])
    if len(valid):
        cv2.circle(img, to_px(valid.ball_x.iloc[0], valid.ball_y.iloc[0], scale, margin), 7, (0, 255, 0), -1)   # start
        cv2.circle(img, to_px(valid.ball_x.iloc[-1], valid.ball_y.iloc[-1], scale, margin), 7, (0, 0, 255), -1)  # end
    return img


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/runs/clip"
    df = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    if "pitch_x" not in df:
        sys.exit("No pitch coordinates yet: run src/homography.py first.")
    meta = json.load(open(os.path.join(run_dir, "meta.json")))

    ball = ball_trajectory(df, meta["n_frames"], meta["fps"])
    ball.to_parquet(os.path.join(run_dir, "ball.parquet"), index=False)
    cv2.imwrite(os.path.join(run_dir, "ball_heatmap.png"), ball_heatmap(ball))
    cv2.imwrite(os.path.join(run_dir, "ball_path.png"), ball_path(ball))

    n = len(ball)
    print(f"Frames with ball detected:   {100 * ball.detected.mean():.1f}%")
    print(f"Frames filled by interpolation: {100 * ball.interpolated.mean():.1f}%")
    print(f"Frames still without ball:    {100 * ball.ball_x.isna().mean():.1f}%")
    print("Saved ball.parquet, ball_heatmap.png, ball_path.png in", run_dir)
