"""
Team heatmaps on the 2D pitch, from the pitch_x, pitch_y columns of tracks.parquet.

Every player position in every frame adds to the map, so the heat shows where a
team spent its time. The result is drawn over the black pitch from pitch.py.

Usage (from the project folder):
    python src/heatmap.py data/runs/clip
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

from pitch import draw_pitch, to_px

PLAYER_CLASS = 1


def team_heatmap(df, team, scale=10, margin=5, blur_m=3.0, colormap=cv2.COLORMAP_INFERNO):
    """BGR image: heatmap of one team (0 or 1) over the pitch."""
    pts = df[(df.class_id == PLAYER_CLASS) & (df.team == team)][["pitch_x", "pitch_y"]]
    return points_heatmap(pts, scale, margin, blur_m, colormap)


def points_heatmap(pts, scale=10, margin=5, blur_m=3.0, colormap=cv2.COLORMAP_INFERNO):
    """BGR image: heatmap of any (pitch_x, pitch_y) points over the pitch (NaN rows ignored).

    blur_m: how much each position is spread out, in meters (bigger = smoother).
    """
    pitch = draw_pitch(scale, margin)
    h, w = pitch.shape[:2]

    pts = pd.DataFrame(pts).dropna()
    density = np.zeros((h, w), np.float32)
    if len(pts):
        cols, rows = zip(*(to_px(x, y, scale, margin) for x, y in pts.itertuples(index=False)))
        cols = np.clip(cols, 0, w - 1)
        rows = np.clip(rows, 0, h - 1)
        np.add.at(density, (rows, cols), 1)

    density = cv2.GaussianBlur(density, (0, 0), sigmaX=blur_m * scale)
    if density.max() > 0:
        density /= density.max()

    heat = cv2.applyColorMap((density * 255).astype(np.uint8), colormap)
    alpha = (np.sqrt(density) * 0.9)[..., None]          # faint areas fade into the black pitch
    out = (pitch * (1 - alpha) + heat * alpha).astype(np.uint8)

    lines = pitch.max(axis=2) > 0                       # keep the pitch lines on top
    out[lines] = pitch[lines]
    return out


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/runs/clip"
    df = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    if "pitch_x" not in df:
        sys.exit("No pitch coordinates yet: run src/homography.py first.")
    for team in (0, 1):
        path = os.path.join(run_dir, f"heatmap_team{team}.png")
        cv2.imwrite(path, team_heatmap(df, team))
        print("Saved", path)
