"""
SoccerVision - Streamlit app.

    streamlit run app.py

One-screen 2 x 2 grid (no page scrolling):
    top-left:     video - upload or open, preview, process with progress bar
    top-right:    pitch view - heatmaps, pass maps, ball heatmap / path, 2D video
    bottom-left:  possession and passes
    bottom-right: teams - kit colors and names
"""
import base64
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ball import ball_heatmap, ball_path, ball_trajectory          # noqa: E402
from heatmap import team_heatmap                                   # noqa: E402
from possession import analyze, draw_passes                        # noqa: E402
import report                                                      # noqa: E402

DATA_DIR = "data"
RUNS_DIR = os.path.join(DATA_DIR, "runs")
# detectors: label -> (weights file, inference size, suffix added to the run folder name)
DETECTORS = {"Original (640 px)": ("weights/YOLOtracking.pt", 640, ""),
             "Small (1280 px)": ("weights/YOLOtracking_small1280.pt", 1280, "_small1280")}
ASSETS = os.path.join(ROOT, "assets")
ACCENT = "#4ade80"

st.set_page_config(page_title="SoccerVision", page_icon=os.path.join(ASSETS, "logo.png"), layout="wide")

# ---------------------------------------------------------------- style
# Dark dashboard look. Each card is a container with a key, which Streamlit exposes
# as the CSS class .st-key-<key>; the cards share the screen height so nothing scrolls.
ROW_H = "calc((100vh - 96px) / 2)"
st.markdown(f"""
<style>
header[data-testid="stHeader"], footer, #MainMenu {{display: none;}}
.block-container {{padding: 0.6rem 1.2rem 0 1.2rem; max-width: 100%;}}
div[data-testid="stVerticalBlock"] {{gap: 0.55rem;}}

.st-key-card_video, .st-key-card_pitch, .st-key-card_stats, .st-key-card_teams {{
    height: {ROW_H}; overflow-y: auto; overflow-x: hidden;
    background: #12161d; border: 1px solid #232a33 !important; border-radius: 16px;
    padding: 0.8rem 1rem !important;
}}
.card-title {{font-size: 0.8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
              color: #8b949e; margin-bottom: .2rem;}}
.card-title span {{color: {ACCENT};}}

/* media fit inside their card */
.st-key-card_video video {{max-height: calc({ROW_H} - 190px); width: 100%; border-radius: 10px;}}
.st-key-card_pitch [data-testid="stImage"] img,
.st-key-card_pitch [data-testid="stImageContainer"] img {{
    max-height: calc({ROW_H} - 120px); width: auto !important; margin: 0 auto; display: block;
    border-radius: 10px;}}
.st-key-card_pitch video {{max-height: calc({ROW_H} - 110px); width: 100%; border-radius: 10px;}}

/* compact uploader and metrics */
[data-testid="stFileUploaderDropzone"] {{padding: .5rem .8rem;}}
[data-testid="stMetricValue"] {{font-size: 1.7rem; color: #f0f6fc;}}
[data-testid="stMetricLabel"] p {{font-size: .78rem; color: #8b949e;}}

.brand {{display: flex; align-items: center; gap: 14px; height: 70px;}}
.brand img.logo {{height: 58px;}}
.brand img.text {{height: 36px;}}
.brand .tag {{margin-left: auto; color: #8b949e; font-size: .85rem;}}
.brand .tag b {{color: {ACCENT};}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def bgr_to_hex(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def card_title(text, accent=""):
    st.markdown(f"<div class='card-title'>{text} <span>{accent}</span></div>", unsafe_allow_html=True)


def run_is_complete(run_dir):
    return all(os.path.exists(os.path.join(run_dir, f)) for f in
               ("tracks.parquet", "meta.json", "teams.json", "homographies.npy",
                "ball.parquet", "possession.json", "passes.csv", "pitch2d.mp4"))


def list_runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted(d for d in os.listdir(RUNS_DIR)
                  if os.path.exists(os.path.join(RUNS_DIR, d, "tracks.parquet")))


def process(video_path, run_dir, bar, detector=("weights/YOLOtracking.pt", 640)):
    """Full pipeline with one progress bar. Steps whose output already exists are skipped,
    so a run started in Colab (e.g. homographies.npy) can be finished here."""
    from homography import add_pitch_coords, compute_homographies
    from render2d import render_2d_video
    from teams import assign_teams
    from tracking import run_tracking, save_run

    os.makedirs(run_dir, exist_ok=True)
    tracks_path = os.path.join(run_dir, "tracks.parquet")

    def step(start, end, text):
        return lambda done, total: bar.progress(start + (end - start) * done / max(total, 1), text=text)

    if not os.path.exists(tracks_path):                                         # 1. tracking
        df, meta = run_tracking(video_path, weights=os.path.join(ROOT, detector[0]), imgsz=detector[1],
                                progress=step(0.0, 0.35, "1/5 Tracking players and ball..."))
        save_run(df, meta, run_dir)
    df = pd.read_parquet(tracks_path)
    meta = json.load(open(os.path.join(run_dir, "meta.json")))

    bar.progress(0.35, text="2/5 Splitting players into teams...")              # 2. teams
    if "team" not in df or not os.path.exists(os.path.join(run_dir, "teams.json")):
        df, info = assign_teams(df)
        json.dump(info, open(os.path.join(run_dir, "teams.json"), "w"), indent=2)
        df.to_parquet(tracks_path, index=False)

    h_path = os.path.join(run_dir, "homographies.npy")                          # 3. pitch coordinates
    if not os.path.exists(h_path):
        H = compute_homographies(video_path, progress=step(0.37, 0.85, "3/5 Pitch calibration (PnLCalib)..."))
        np.save(h_path, H)
    if "pitch_x" not in df:
        df = add_pitch_coords(df, np.load(h_path))
        df.to_parquet(tracks_path, index=False)

    bar.progress(0.85, text="4/5 Ball path, possession and passes...")         # 4. ball + stats
    ball = ball_trajectory(df, meta["n_frames"], meta["fps"])
    ball.to_parquet(os.path.join(run_dir, "ball.parquet"), index=False)
    summary, passes, _ = analyze(df, ball, meta["fps"])
    json.dump(summary, open(os.path.join(run_dir, "possession.json"), "w"), indent=2)
    passes.to_csv(os.path.join(run_dir, "passes.csv"), index=False)

    teams = json.load(open(os.path.join(run_dir, "teams.json")))                # 5. 2D video
    render_2d_video(df, ball, meta["fps"], meta["n_frames"], teams["team_colors_bgr"],
                    os.path.join(run_dir, "pitch2d.mp4"),
                    progress=step(0.88, 1.0, "5/5 Rendering the 2D video..."))
    bar.progress(1.0, text="Done")


@st.cache_data
def load_run(run_dir, _mtime):
    """Everything the dashboard needs. _mtime refreshes the cache after reprocessing."""
    tracks = pd.read_parquet(os.path.join(run_dir, "tracks.parquet"))
    ball = pd.read_parquet(os.path.join(run_dir, "ball.parquet"))
    passes = pd.read_csv(os.path.join(run_dir, "passes.csv"))
    summary = json.load(open(os.path.join(run_dir, "possession.json")))
    teams = json.load(open(os.path.join(run_dir, "teams.json")))
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    return tracks, ball, passes, summary, teams, meta


@st.cache_data
def cached_team_heatmap(run_dir, team, _tracks, _mtime):
    return team_heatmap(_tracks, team)


@st.cache_data(show_spinner=False)
def zip_run(run_dir, _mtime):
    """All files of a run in one zip (a Space's disk is lost on restart, so results are downloaded)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(run_dir)):
            p = os.path.join(run_dir, f)
            if os.path.isfile(p):
                z.write(p, f)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def cached_report(run_dir, ctx_json, _ctx):
    """AI report, cached in memory per run + statistics (and on disk by report.py).
    Errors are raised, so they are not cached and the next click tries again."""
    text, _ = report.get_report(run_dir, _ctx)
    return text


_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)


def _report_body(run_dir, ctx):
    ctx_json = json.dumps(ctx, sort_keys=True, default=str)
    try:
        with st.spinner("Writing the report with Gemini..."):
            text = cached_report(run_dir, ctx_json, ctx)
        st.markdown(text)
    except Exception as e:                                   # missing key, quota, network...
        st.error(f"Could not generate the report: {e}")
        return
    if st.button("Regenerate", help="Ask the model again (uses the API)"):
        report.get_report(run_dir, ctx, force=True)
        cached_report.clear()
        st.rerun()


if _dialog:
    @_dialog("Match report", width="large")
    def report_dialog(run_dir, ctx):
        _report_body(run_dir, ctx)
else:                                                         # very old Streamlit: show in an expander
    def report_dialog(run_dir, ctx):
        with st.expander("Match report", expanded=True):
            _report_body(run_dir, ctx)


def pick(label, options):
    """Pill buttons if this Streamlit has them, otherwise a horizontal radio."""
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(label, options, default=options[0], label_visibility="collapsed")
        return choice or options[0]
    return st.radio(label, options, horizontal=True, label_visibility="collapsed")


# ---------------------------------------------------------------- header
st.markdown(
    f"<div class='brand'>"
    f"<img class='logo' src='data:image/png;base64,{img_b64(os.path.join(ASSETS, 'logo.png'))}'>"
    f"<img class='text' src='data:image/png;base64,{img_b64(os.path.join(ASSETS, 'logo_text.png'))}'>"
    f"<div class='tag'>AI match analysis · <b>tracking · possession · passes</b></div></div>",
    unsafe_allow_html=True)

if "run_dir" not in st.session_state:
    st.session_state.run_dir = None

top_left, top_right = st.columns(2)
bottom_left, bottom_right = st.columns(2)

# ---------------------------------------------------------------- top-left: video
with top_left:
    with st.container(border=True, key="card_video"):
        card_title("Match video")
        source = st.radio("Source", ["Upload", "Processed videos"], horizontal=True,
                          label_visibility="collapsed")

        if source == "Upload":
            up = st.file_uploader("Match video", type=["mp4", "mov", "avi", "mkv"],
                                  label_visibility="collapsed")
            if up is not None:
                os.makedirs(DATA_DIR, exist_ok=True)
                video_path = os.path.join(DATA_DIR, up.name)
                if not os.path.exists(video_path):
                    with open(video_path, "wb") as f:
                        f.write(up.getbuffer())
                avail = [k for k, v in DETECTORS.items() if os.path.exists(os.path.join(ROOT, v[0]))] \
                    or list(DETECTORS)[:1]
                det_name = st.selectbox("Detector", avail, help="Tracking model and inference size") \
                    if len(avail) > 1 else avail[0]
                det_weights, det_size, det_suffix = DETECTORS[det_name]
                run_dir = os.path.join(RUNS_DIR, os.path.splitext(up.name)[0] + det_suffix)

                if run_is_complete(run_dir):
                    st.session_state.run_dir = run_dir
                elif st.button("Process video", type="primary"):
                    bar = st.progress(0.0, text="Starting...")
                    process(video_path, run_dir, bar, (det_weights, det_size))
                    st.session_state.run_dir = run_dir
                st.video(video_path)
        else:
            runs = list_runs()
            if not runs:
                st.info("No processed videos in data/runs yet.")
            else:
                name = st.selectbox("Processed videos", runs, label_visibility="collapsed")
                run_dir = os.path.join(RUNS_DIR, name)
                video = json.load(open(os.path.join(run_dir, "meta.json"))).get("video", "")
                if run_is_complete(run_dir):
                    st.session_state.run_dir = run_dir
                elif st.button("Finish processing", type="primary"):
                    bar = st.progress(0.0, text="Starting...")
                    process(os.path.join(DATA_DIR, video), run_dir, bar)
                    st.session_state.run_dir = run_dir
                if os.path.exists(os.path.join(DATA_DIR, video)):
                    st.video(os.path.join(DATA_DIR, video))

run_dir = st.session_state.run_dir
if not run_dir or not run_is_complete(run_dir):
    for col, key, title in ((top_right, "card_pitch", "Pitch view"),
                            (bottom_left, "card_stats", "Possession & passes"),
                            (bottom_right, "card_teams", "Teams")):
        with col:
            with st.container(border=True, key=key):
                card_title(title)
                st.caption("Upload and process a video, or open a processed one.")
    st.stop()

mtime = os.path.getmtime(os.path.join(run_dir, "possession.json"))
tracks, ball, passes, summary, teams, meta = load_run(run_dir, mtime)
colors = [bgr_to_hex(c) for c in teams["team_colors_bgr"]]

# ---------------------------------------------------------------- bottom-right: teams
# (filled before the other cards because they use the team names)
with bottom_right:
    with st.container(border=True, key="card_teams"):
        card_title("Teams", "detected by jersey color")
        names = []
        for t in (0, 1):
            c1, c2, c3 = st.columns([1, 5, 2], vertical_alignment="center")
            c1.markdown(f"<div style='width:38px;height:38px;border-radius:50%;border:2px solid #e6edf3;"
                        f"background:{colors[t]}'></div>", unsafe_allow_html=True)
            names.append(c2.text_input(f"Team {t}", value=f"Team {t}", key=f"name_{t}_{run_dir}",
                                       label_visibility="collapsed"))
            c3.caption(f"{teams['tracks_per_team'].get(str(t), 0)} tracks")
        st.download_button("Download results (zip)", zip_run(run_dir, mtime),
                           file_name=f"{os.path.basename(run_dir)}_results.zip", mime="application/zip",
                           key="btn_download")
        st.caption(f"Referees / goalkeepers: {teams['tracks_per_team'].get('-1', 0)} tracks · "
                   f"{meta['video']} · {meta['n_frames'] / meta['fps']:.0f} s · {meta['fps']:.0f} fps")

# ---------------------------------------------------------------- bottom-left: stats
with bottom_left:
    with st.container(border=True, key="card_stats"):
        card_title("Possession & passes")
        p0, p1 = summary["possession_pct"]["0"], summary["possession_pct"]["1"]
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;font-weight:700;font-size:1.05rem'>"
            f"<span>{names[0]} <span style='color:{ACCENT}'>{p0:.0f}%</span></span>"
            f"<span><span style='color:{ACCENT}'>{p1:.0f}%</span> {names[1]}</span></div>"
            f"<div style='display:flex;height:14px;border-radius:7px;overflow:hidden;margin:.35rem 0 .6rem 0;"
            f"border:1px solid #30363d'>"
            f"<div style='width:{p0}%;background:{colors[0]}'></div>"
            f"<div style='width:{p1}%;background:{colors[1]}'></div></div>",
            unsafe_allow_html=True)

        m = st.columns(4)
        m[0].metric(f"Passes · {names[0]}", summary["passes_completed"]["0"])
        m[1].metric(f"Lost · {names[0]}", summary["possessions_lost"]["0"])
        m[2].metric(f"Passes · {names[1]}", summary["passes_completed"]["1"])
        m[3].metric(f"Lost · {names[1]}", summary["possessions_lost"]["1"])

        c1, c2, c3 = st.columns([3, 1.2, 1.2], vertical_alignment="center")
        c1.caption(f"Possession known for {summary['frames_with_known_possession_pct']}% of the video "
                   f"(the ball must be detected to know who has it).")
        if c3.button("AI report", type="primary", key="btn_report"):
            report_dialog(run_dir, report.build_context(summary, passes, ball, tracks, teams, meta, names))
        with c2.popover("All passes"):
            show = passes.copy()
            show["team"] = show.team.map({0: names[0], 1: names[1]})
            st.dataframe(show[["team", "kind", "start_s", "end_s", "length_m"]], hide_index=True)

# ---------------------------------------------------------------- top-right: pitch view
with top_right:
    with st.container(border=True, key="card_pitch"):
        card_title("Pitch view")
        views = [f"Heatmap {names[0]}", f"Heatmap {names[1]}", f"Passes {names[0]}",
                 f"Passes {names[1]}", "Ball heatmap", "Ball path", "2D video"]
        view = pick("View", views)
        i = views.index(view)

        if i in (0, 1):
            st.image(cached_team_heatmap(run_dir, i, tracks, mtime), channels="BGR")
        elif i in (2, 3):
            st.image(draw_passes(passes, i - 2), channels="BGR")
            st.caption("Cyan = completed pass · red = possession lost")
        elif view == "Ball heatmap":
            st.image(ball_heatmap(ball), channels="BGR")
        elif view == "Ball path":
            length = float(ball.t.max())
            start, end = st.slider("Time window (s)", 0.0, length, (0.0, min(10.0, length)), step=0.5,
                                   label_visibility="collapsed")
            st.image(ball_path(ball, start, end), channels="BGR")
            st.caption("Yellow = detected · grey = gap filled · green = start · red = end")
        else:
            st.video(os.path.join(run_dir, "pitch2d.mp4"))
            st.caption("Filled = players in kit colors · grey rings = referees/keepers · yellow = ball")
