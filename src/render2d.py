"""
2D video: players (team colors) and the ball moving on the pitch, one frame per video frame.

Written as H.264 MP4 with imageio-ffmpeg, so it plays in the browser (Streamlit).

Usage (from the project folder):
    python src/render2d.py data/runs/clip   -> data/runs/clip/pitch2d.mp4
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

from pitch import draw_pitch, to_px

PLAYER_CLASS = 1
OTHER_COLOR = (150, 150, 150)       # referees / goalkeepers (team -1)
BALL_COLOR = (0, 220, 255)


def smooth_players(players, window=5):
    """Moving average of each track's pitch position, to remove jitter."""
    players = players.sort_values(["track_id", "frame_id"]).copy()
    for c in ("pitch_x", "pitch_y"):
        players[c] = (players.groupby("track_id")[c]
                      .transform(lambda s: s.rolling(window, center=True, min_periods=1).mean()))
    return players


def render_2d_video(tracks, ball, fps, n_frames, team_colors_bgr, out_path,
                    scale=8, margin=5, progress=None):
    import imageio_ffmpeg

    base = draw_pitch(scale, margin)
    h, w = base.shape[:2]
    players = tracks[(tracks.class_id == PLAYER_CLASS)].dropna(subset=["pitch_x", "pitch_y"])
    players = smooth_players(players)
    by_frame = {f: g[["pitch_x", "pitch_y", "team"]].to_numpy() for f, g in players.groupby("frame_id")}
    ball_xy = ball.set_index("frame_id")[["ball_x", "ball_y"]].reindex(range(n_frames)).to_numpy()

    colors = {0: tuple(team_colors_bgr[0]), 1: tuple(team_colors_bgr[1]), -1: OTHER_COLOR}
    radius = max(3, int(0.9 * scale))

    writer = imageio_ffmpeg.write_frames(out_path, (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="rgb24", macro_block_size=2, quality=7)
    writer.send(None)
    for f in range(n_frames):
        img = base.copy()
        for x, y, team in by_frame.get(f, []):
            p = to_px(x, y, scale, margin)
            if int(team) in (0, 1):
                cv2.circle(img, p, radius, colors[int(team)], -1, cv2.LINE_AA)
                cv2.circle(img, p, radius, (255, 255, 255), 1, cv2.LINE_AA)    # outline: dark kits stay visible
            else:
                cv2.circle(img, p, radius, OTHER_COLOR, 2, cv2.LINE_AA)        # referees/keepers: hollow ring
        bx, by = ball_xy[f]
        if not np.isnan(bx):
            b = to_px(bx, by, scale, margin)
            cv2.circle(img, b, max(3, int(radius * 0.6)), BALL_COLOR, -1, cv2.LINE_AA)
            cv2.circle(img, b, max(3, int(radius * 0.6)), (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"{f / fps:5.1f} s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (200, 200, 200), 1, cv2.LINE_AA)
        writer.send(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if progress:
            progress(f + 1, n_frames)
    writer.close()


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/runs/clip"
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    teams = json.load(open(os.path.join(run_dir, "teams.json")))
    tracks = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    ball = pd.read_parquet(os.path.join(run_dir, "ball.parquet"))
    out = os.path.join(run_dir, "pitch2d.mp4")
    render_2d_video(tracks, ball, meta["fps"], meta["n_frames"], teams["team_colors_bgr"], out)
    print("Saved", out)
