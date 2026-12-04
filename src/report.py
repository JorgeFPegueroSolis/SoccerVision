"""
SoccerVision - AI match report.

Takes the numbers and images the pipeline already produced for one run, sends them to Gemini and
returns a short written report. The report is cached on disk (run_dir/report_<signature>.md), so asking
again for the same run - even after restarting the app - never calls the model a second time.
The signature changes only when the statistics, the team names or the model change.

    pip install google-genai
    set GEMINI_API_KEY   (environment variable, or .streamlit/secrets.toml -> GEMINI_API_KEY = "...")
    optional: GEMINI_MODEL (default below)
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

DEFAULT_MODEL = "gemini-2.5-flash"
PITCH_L, PITCH_W = 105.0, 68.0

# images sent to the model, in this order (missing files are skipped)
IMAGES = [("heatmap_team0.png", "Heatmap of team 0 (where its players spent time)"),
          ("heatmap_team1.png", "Heatmap of team 1 (where its players spent time)"),
          ("passes_team0.png", "Passes of team 0 (cyan = completed, red = possession lost)"),
          ("passes_team1.png", "Passes of team 1 (cyan = completed, red = possession lost)"),
          ("ball_heatmap.png", "Ball heatmap"),
          ("ball_path.png", "Ball path (yellow = detected, grey = gap filled)")]

SYSTEM_PROMPT = """You are a soccer analyst writing a short match report from the output of a computer-vision pipeline.

Rules:
- Use ONLY the numbers in the statistics block. Never invent scores, players, names, minutes or events.
- The attack direction is unknown, so describe the pitch as left / middle / right thirds, never as "attacking" or "defending" third.
- Refer to the teams by the names given in the statistics.
- If a figure is based on very few events (fewer than ~5 passes) or the ball was detected in less than ~30% of the frames, say the conclusion is tentative.
- The images are heatmaps, pass maps and a ball path of this clip; use them to support the text, do not describe them one by one.
- Plain, neutral language for a coach or a fan. 250-300 words. Markdown, with exactly these sections:
## Summary
## Possession
## Passing
## Team positioning
## Ball movement
## Data reliability"""


# ------------------------------------------------------------------ statistics
def _thirds(x):
    """Share (%) of values in the left / middle / right third of the pitch."""
    x = pd.Series(x).dropna()
    if not len(x):
        return None
    cuts = pd.cut(x, [-1e9, PITCH_L / 3, 2 * PITCH_L / 3, 1e9], labels=["left", "middle", "right"])
    pct = cuts.value_counts(normalize=True) * 100
    return {k: round(float(pct.get(k, 0)), 1) for k in ("left", "middle", "right")}


def build_context(summary, passes, ball, tracks, teams, meta, names):
    """Plain dict with every number the report may use."""
    secs = meta["n_frames"] / meta["fps"]
    ctx = {"clip": {"seconds": round(secs, 1), "fps": round(meta["fps"], 1)}, "teams": {}}

    for t in (0, 1):
        k = str(t)
        p = passes[(passes.team == t)] if len(passes) else passes
        done = p[p.kind == "completed"] if len(p) else p
        lost = p[p.kind != "completed"] if len(p) else p
        info = {
            "name": names[t],
            "kit_color_bgr": teams["team_colors_bgr"][t],
            "tracks": teams["tracks_per_team"].get(k, 0),
            "possession_pct": summary["possession_pct"][k],
            "passes_completed": summary["passes_completed"][k],
            "possessions_lost": summary["possessions_lost"][k],
        }
        if len(done):
            info["avg_pass_length_m"] = round(float(done.length_m.mean()), 1)
            info["longest_pass_m"] = round(float(done.length_m.max()), 1)
            info["completed_passes_start_in_thirds_pct"] = _thirds(done.x0)
        if {"team", "pitch_x"} <= set(tracks.columns):
            pos = tracks[tracks.team == t]
            info["player_time_in_thirds_pct"] = _thirds(pos.pitch_x)
            if pos.pitch_x.notna().any():
                info["mean_position_m"] = {"x": round(float(pos.pitch_x.mean()), 1),
                                           "y": round(float(pos.pitch_y.mean()), 1)}
        ctx["teams"][k] = info

    ctx["possession_known_pct_of_video"] = summary["frames_with_known_possession_pct"]
    ctx["possession_spells"] = summary.get("spells")

    b = ball.dropna(subset=["ball_x"])
    ctx["ball"] = {"detected_pct_of_frames": round(float(ball.detected.mean() * 100), 1) if "detected" in ball else None,
                   "visible_incl_interpolated_pct": round(len(b) / max(len(ball), 1) * 100, 1),
                   "time_in_thirds_pct": _thirds(b.ball_x)}
    ctx["pitch"] = "105 x 68 m; x runs along the length, y across; attack direction unknown"
    return ctx


def signature(ctx, model):
    raw = json.dumps({"ctx": ctx, "model": model}, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def report_path(run_dir, sig):
    return os.path.join(run_dir, f"report_{sig}.md")


# ------------------------------------------------------------------ Gemini
def get_api_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    try:                                    # Streamlit secrets (optional)
        import streamlit as st
        return st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return None


def get_model():
    model = os.environ.get("GEMINI_MODEL")
    if not model:
        try:
            import streamlit as st
            model = st.secrets.get("GEMINI_MODEL")
        except Exception:
            pass
    return model or DEFAULT_MODEL


def _call_gemini(prompt, images, api_key, model):
    from google import genai
    from google.genai import types

    parts = [prompt]
    for caption, data in images:
        parts += [caption, types.Part.from_bytes(data=data, mime_type="image/png")]
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model, contents=parts,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3))
    if not resp.text:
        raise RuntimeError("Gemini returned an empty answer.")
    return resp.text.strip()


def get_report(run_dir, ctx, model=None, api_key=None, call=_call_gemini, force=False):
    """Report text for this run. Reads the disk cache first; calls the model only on a miss.
    Errors are raised (never cached), so the next click simply tries again."""
    model = model or get_model()
    path = report_path(run_dir, signature(ctx, model))
    if not force and os.path.exists(path):
        return open(path, encoding="utf-8").read(), True

    api_key = api_key or get_api_key()
    if not api_key:
        raise RuntimeError("No Gemini API key found. Set GEMINI_API_KEY (environment variable "
                           "or .streamlit/secrets.toml).")

    images = []
    for fname, caption in IMAGES:
        f = os.path.join(run_dir, fname)
        if os.path.exists(f):
            images.append((caption, open(f, "rb").read()))

    prompt = "Statistics of this clip (JSON):\n" + json.dumps(ctx, indent=2, default=str)
    text = call(prompt, images, api_key, model)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text, False
