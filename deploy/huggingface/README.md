# Deploying on Hugging Face Spaces

SoccerVision runs as a **Docker Space** (the Streamlit SDK is no longer available for new Spaces).

1. Create a Space with the **Docker** SDK, visibility **Protected**, and a GPU (NVIDIA T4 small was enough). Set the sleep time so it stops billing when idle.
2. Add the Gemini key as a Space **secret** named `GEMINI_API_KEY` (never commit it).
3. Clone the Space repository and copy this project into it: `app.py`, `src/`, `assets/`, `.streamlit/config.toml`, `Dockerfile`, `requirements.txt`, `weights/`.
4. Use `space_README_header.md` (in this folder) as the **`README.md` of the Space**. Its YAML header sets `sdk: docker` and `app_port: 7860`. The Space needs the file to be named `README.md`.
5. Track the binary files with Git LFS (weights, images, videos, `.npy`) before the first push:
   ```bash
   git lfs track "*.pt" "*.png" "*.jpg" "*.mp4" "*.parquet" "*.npy" "weights/MV_kp" "weights/MV_lines"
   ```
6. Push. The first build takes several minutes.

Notes: the Space disk is temporary, so results are lost on sleep or restart. The app has a **Download results (zip)** button for that reason.
