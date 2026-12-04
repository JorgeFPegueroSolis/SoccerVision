"""
Possession and passes, from tracks.parquet (players + teams + pitch coords) and
ball.parquet (one ball position per frame, from ball.py).

1. Ball owner: in each frame, the closest player (team 0 or 1) within
   control_radius meters of the ball, but only while the ball moves slower than
   max_control_speed (a ball at the feet moves at running speed; a pass is faster,
   so a pass flying past a player is not counted as him having the ball).
   Nobody close enough, or the ball too fast = loose ball.
2. Spells: a player only "has" the ball if he stays the owner for at least
   min_control_s seconds in a row (removes flicker when players pass close by).
   Spells of the same player separated by a short loose stretch are merged.
3. Possession %: frames in each team's spells; a loose ball or a missing ball counts
   for the team that last had it, for up to max_hold_s seconds.
4. Passes: between one spell and the next (at most max_pass_gap_s apart):
   - same team, different player, ball moved >= min_pass_dist m -> completed pass
   - other team                                                   -> possession lost

Usage (from the project folder):
    python src/possession.py data/runs/clip
    -> possession.json, passes.csv, passes_team0.png, passes_team1.png
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

from pitch import draw_pitch, to_px

PLAYER_CLASS = 1


def ball_speed(ball, fps):
    """Ball speed in m/s per frame (NaN where the position is unknown)."""
    dx = ball.ball_x.diff().shift(-1).add(ball.ball_x.diff()) / 2      # centered difference
    dy = ball.ball_y.diff().shift(-1).add(ball.ball_y.diff()) / 2
    return np.hypot(dx, dy) * fps


def ball_owner_per_frame(tracks, ball, fps, control_radius=2.0, max_control_speed=10.0):
    """DataFrame indexed by frame_id: owner track_id (-1 = nobody) and team (-1)."""
    ball = ball.sort_values("frame_id").reset_index(drop=True)
    n_frames = len(ball)
    slow = ball_speed(ball, fps).fillna(0) <= max_control_speed
    ball = ball[slow]
    players = tracks[(tracks.class_id == PLAYER_CLASS) & (tracks.team >= 0)]
    players = players.dropna(subset=["pitch_x", "pitch_y"])
    b = ball.dropna(subset=["ball_x", "ball_y"])[["frame_id", "ball_x", "ball_y"]]

    m = players.merge(b, on="frame_id")
    m["dist"] = np.hypot(m.pitch_x - m.ball_x, m.pitch_y - m.ball_y)
    nearest = m.loc[m.groupby("frame_id").dist.idxmin()]
    nearest = nearest[nearest.dist <= control_radius]

    owner = pd.DataFrame(index=pd.RangeIndex(n_frames, name="frame_id"))
    owner["track_id"] = nearest.set_index("frame_id").track_id
    owner["team"] = nearest.set_index("frame_id").team
    return owner.fillna(-1).astype(int)


def possession_spells(owner, min_frames=3, merge_gap=10):
    """List of spells: track_id, team, start_frame, end_frame (inclusive)."""
    tid = owner.track_id.to_numpy()
    runs, start = [], 0
    for f in range(1, len(tid) + 1):                       # run-length encoding
        if f == len(tid) or tid[f] != tid[start]:
            if tid[start] != -1 and f - start >= min_frames:
                runs.append([int(tid[start]), int(owner.team.iloc[start]), start, f - 1])
            start = f

    spells = []
    for r in runs:                                          # merge same player, short gap
        if spells and spells[-1][0] == r[0] and r[2] - spells[-1][3] <= merge_gap:
            spells[-1][3] = r[3]
        else:
            spells.append(r)
    return pd.DataFrame(spells, columns=["track_id", "team", "start_frame", "end_frame"])


def possession_per_frame(spells, n_frames, max_hold):
    """Team in possession per frame (-1 = unknown)."""
    team = np.full(n_frames, -1)
    for i, s in enumerate(spells.itertuples()):
        team[s.start_frame:s.end_frame + 1] = s.team
        # after the spell: the team keeps it until the next spell, for at most max_hold frames
        nxt = spells.start_frame.iloc[i + 1] if i + 1 < len(spells) else n_frames
        hold_end = min(nxt, s.end_frame + 1 + max_hold)
        team[s.end_frame + 1:hold_end] = s.team
    return team


def find_passes(spells, ball, fps, max_pass_gap_s=3.0, min_pass_dist=3.0):
    """Completed passes and lost possessions between consecutive spells."""
    pos = ball.set_index("frame_id")[["ball_x", "ball_y"]]
    rows = []
    for a, b in zip(spells.itertuples(), spells.iloc[1:].itertuples()):
        if (b.start_frame - a.end_frame) > max_pass_gap_s * fps:
            continue                                        # too long: we don't know what happened
        x0, y0 = pos.loc[a.end_frame]
        x1, y1 = pos.loc[b.start_frame]
        dist = float(np.hypot(x1 - x0, y1 - y0))
        if a.team == b.team:
            if a.track_id == b.track_id or dist < min_pass_dist:
                continue                                    # same player, or likely a tracking ID switch
            kind = "completed"
        else:
            kind = "lost"
        rows.append(dict(team=a.team, kind=kind, from_track=a.track_id, to_track=b.track_id,
                         start_frame=a.end_frame, end_frame=b.start_frame,
                         start_s=round(a.end_frame / fps, 2), end_s=round(b.start_frame / fps, 2),
                         x0=x0, y0=y0, x1=x1, y1=y1, length_m=round(dist, 1)))
    return pd.DataFrame(rows, columns=["team", "kind", "from_track", "to_track", "start_frame",
                                       "end_frame", "start_s", "end_s", "x0", "y0", "x1", "y1",
                                       "length_m"])


def analyze(tracks, ball, fps, control_radius=2.0, max_control_speed=10.0, min_control_s=0.2,
            max_hold_s=3.0, max_pass_gap_s=3.0, min_pass_dist=3.0):
    """Everything at once -> (summary dict, passes DataFrame, per-frame possession array)."""
    owner = ball_owner_per_frame(tracks, ball, fps, control_radius, max_control_speed)
    spells = possession_spells(owner, max(1, int(min_control_s * fps)), merge_gap=int(0.4 * fps))
    team_per_frame = possession_per_frame(spells, len(ball), int(max_hold_s * fps))
    passes = find_passes(spells, ball, fps, max_pass_gap_s, min_pass_dist)

    known = team_per_frame[team_per_frame >= 0]
    summary = {
        "possession_pct": {t: round(100 * float(np.mean(known == t)), 1) if len(known) else 0.0
                           for t in (0, 1)},
        "frames_with_known_possession_pct": round(100 * len(known) / len(ball), 1),
        "passes_completed": {t: int(((passes.team == t) & (passes.kind == "completed")).sum())
                             for t in (0, 1)},
        "possessions_lost": {t: int(((passes.team == t) & (passes.kind == "lost")).sum())
                             for t in (0, 1)},
        "spells": len(spells),
    }
    return summary, passes, team_per_frame


def draw_passes(passes, team, scale=10, margin=5):
    """Pass map for one team: completed passes in cyan, lost possessions in red."""
    img = draw_pitch(scale, margin)
    for p in passes[passes.team == team].itertuples():
        color = (255, 255, 0) if p.kind == "completed" else (0, 0, 255)
        a = to_px(p.x0, p.y0, scale, margin)
        b = to_px(p.x1, p.y1, scale, margin)
        cv2.arrowedLine(img, a, b, color, 2, cv2.LINE_AA, tipLength=0.08)
        cv2.circle(img, a, 4, color, -1)
    return img


if __name__ == "__main__":
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/runs/clip"
    tracks = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    ball = pd.read_parquet(os.path.join(run_dir, "ball.parquet"))
    fps = json.load(open(os.path.join(run_dir, "meta.json")))["fps"]

    summary, passes, _ = analyze(tracks, ball, fps)
    with open(os.path.join(run_dir, "possession.json"), "w") as f:
        json.dump(summary, f, indent=2)
    passes.to_csv(os.path.join(run_dir, "passes.csv"), index=False)
    for team in (0, 1):
        cv2.imwrite(os.path.join(run_dir, f"passes_team{team}.png"), draw_passes(passes, team))

    print("Possession %:            ", summary["possession_pct"])
    print("Frames with known possession:", f"{summary['frames_with_known_possession_pct']}%")
    print("Passes completed:        ", summary["passes_completed"])
    print("Possessions lost:        ", summary["possessions_lost"])
    print("Saved possession.json, passes.csv, passes_team0.png, passes_team1.png in", run_dir)
