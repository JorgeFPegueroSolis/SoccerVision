<p align="center">
  <img src="assets/logo_text.png" alt="SoccerVision" width="420">
</p>

<p align="center"><b>AI-powered soccer match analysis from a single broadcast video.</b><br>
Capstone project for ITAI 2277 at HCC.</p>

<p align="center">
  <a href="https://huggingface.co/spaces/JFpeguero/soccervision">Live demo (Hugging Face Space)</a> ·
  <a href="docs/SoccerVision_Presentation_JorgePeguero_ITAI2277.pdf">Final presentation</a> ·
  <a href="https://www.linkedin.com/in/jorge-felix-peguero-solis">LinkedIn</a>
</p>

> **Demo video:** *add the link here once it is recorded.*
> The Space is protected and runs on a paid GPU, so it is paused when not in use. If you want to try it, contact me on LinkedIn.

![SoccerVision app](examples/app_screenshot.png)

## What it does

Professional soccer data from providers like Opta or Wyscout is expensive. SoccerVision gets useful match statistics from a normal broadcast video:

- Detects and tracks players, referees and the ball.
- Splits players into two teams by jersey color.
- Maps every player and the ball onto a real 105 x 68 m pitch (homography).
- Computes ball trajectory, possession and passes.
- Draws team heatmaps, pass maps, ball path and a 2D replay of the match.
- Writes a match report with Gemini, based only on the computed numbers.
- Runs in a Streamlit app, deployed as a Docker Space on Hugging Face.

## Pipeline

![Pipeline](docs/images/pipeline.png)

| Step | File | How it works |
|---|---|---|
| 1. Tracking | `src/tracking.py` | Fine-tuned YOLOv8m detector with BoT-SORT. Also saves the median jersey color (LAB) of each player box. |
| 2. Teams | `src/teams.py` | Median color per track, KMeans with 2 clusters, far tracks become "other" (referees, goalkeepers). |
| 3. Homography | `src/homography.py` | PnLCalib estimates the camera every 5th frame. Image points become pitch meters (players: feet; ball: box center). |
| 4. Ball | `src/ball.py` | One ball per frame, jump filter (40 m/s), gaps up to 1 s filled by interpolation, light smoothing. |
| 5. Possession | `src/possession.py` | Owner = nearest player within 2 m while the ball is slow; passes are changes of owner inside a team. |
| 6. Visuals | `src/heatmap.py`, `src/pitch.py`, `src/render2d.py` | Heatmaps, pass maps and the 2D video, drawn on a real-size pitch. |
| 7. Report | `src/report.py` | One Gemini call over the computed statistics, cached on disk. |
| 8. App | `app.py` | Streamlit dashboard, results download (zip) and AI report. |

All pitch coordinates are in **meters** (x: 0 to 105, y: 0 to 68, origin at the top-left corner). The images only draw them at 10 pixels per meter.

## Results

**Detector** (SoccerNet test split, fine-tuned YOLOv8m):

| | Pretrained | Fine-tuned (all) | Ball | Player |
|---|---|---|---|---|
| mAP50 | 0.518 | 0.665 | 0.357 | 0.972 |
| mAP50-95 | 0.272 | 0.371 | 0.121 | 0.621 |
| Precision | 0.648 | 0.781 | 0.612 | 0.949 |
| Recall | 0.542 | 0.674 | 0.394 | 0.953 |

**Tracker** (SoccerNet-Tracking test): BoT-SORT IDF1 69.1, MOTA 89.2, 3,167 ID switches (ByteTrack 65.0 / 4,363, OC-SORT 65.9 / 4,313).

**End to end, compared with my own annotations of 4 broadcast clips** (see `evaluation/`):

| Clip | Team | Completed passes (pipeline / annotated) | Possession seconds (pipeline / annotated) |
|---|---|---|---|
| Real Madrid vs Girona (116 s) | Madrid | 17 / 27 | 72.6 / 74.4 |
| | Girona | 2 / 11 | 19.8 / 34.0 |
| Arsenal vs Man City (62 s) | Arsenal | 0 / 1 | 6.1 / 6.0 |
| | Man City | 6 / 11 | 45.9 / 54.7 |
| Barça vs Madrid (57 s) | Barça | 3 / 5 | 11.7 / 24.0 |
| | Madrid | 6 / 10 | 32.7 / 30.0 |
| Depor vs Valladolid (75 s) | both (team split failed) | 7 / 11 | not reported |
| **Total** | | **41 / 76** | about 10 points average error in possession % |

Possession time is close for the team that has the ball most of the time. Pass counting is the weakest part: only 41 of 76 annotated completed passes were found.

## Example outputs (Real Madrid vs Girona clip)

<p align="center">
  <img src="examples/heatmap_team0.png" width="32%" alt="Team 0 heatmap">
  <img src="examples/heatmap_team1.png" width="32%" alt="Team 1 heatmap">
  <img src="examples/ball_path.png" width="32%" alt="Ball path">
</p>

A finished 2D replay and statistics from this run are in [`examples/madrid_girona_run/`](examples/madrid_girona_run/).

## Limitations

- The ball is small and often missed (recall 0.394), so passes and possession are underestimated.
- A ball in the air is drawn where its image position touches the ground.
- Team clustering assumes two clearly different kits; it failed on one clip.
- Camera cuts, replays and close-ups break the calibration, and those frames are left empty.
- The evaluation uses 4 clips annotated by hand, so it checks the order of magnitude, not a full benchmark.

## Run it locally

You need Python 3.12 and, for reasonable speed, an NVIDIA GPU.

```bash
git clone https://github.com/<your-user>/SoccerVision.git
cd SoccerVision
python -m venv venv
venv\Scripts\activate            # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

1. Download the model weights into `weights/` (see [`weights/README.md`](weights/README.md)).
2. Optional, for the AI report: set a Gemini key as an environment variable. Never commit it.
   ```bash
   set GEMINI_API_KEY=your_key      # Linux/Mac: export GEMINI_API_KEY=your_key
   ```
   Or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in (that file is git-ignored).
3. Start the app:
   ```bash
   streamlit run app.py
   ```

With Docker (this is how the Hugging Face Space runs): `docker build -t soccervision .` then `docker run -p 7860:7860 soccervision`. The weights must be in `weights/` before building.

## Repository structure

```
app.py                Streamlit app
src/                  pipeline modules (+ src/pnlcalib, third-party)
weights/              model weights go here (not committed, see weights/README.md)
notebooks/            training and Colab notebooks
evaluation/           my hand annotations and how they were used
examples/             screenshots and one finished run
docs/                 reports for the 5 phases and the final presentation
deploy/huggingface/   Hugging Face Space configuration
```

## Project phases

| Phase | Document |
|---|---|
| 1. Project definition | [Proposal deck](docs/Phase01_ProjectProposal_JorgePeguero_ITAI2277.pptx) |
| 2. Data | [Data documentation](docs/Phase02_DataDocumentation_JorgePeguero_ITAI2277.pdf) |
| 3. Models | [Report](docs/Phase03_ModelDevelopment_JorgePeguero_ITAI2277.docx) |
| 4. Integrated system | [Report](docs/Phase04_IntegratedSystemPrototype_JorgePeguero_ITAI2277.pdf) · [Pipeline demo](docs/Phase04_PipelineDemo_JorgePeguero_ITAI2277.pdf) |
| 5. Deployment and final improvements | [Report](docs/Phase05_FinalImprovements_JorgePeguero_ITAI2277.pdf) |
| Final presentation | [PDF](docs/SoccerVision_Presentation_JorgePeguero_ITAI2277.pdf) |

## How it was built

The data exploration, data preparation and model training were done by hand. For the pipeline, the app and the deployment, I designed the architecture and chose the frameworks and the platform, and then worked with an AI agent to build it, asking it to look for gaps and to check whether each deployment option was still available. The documentation started as my own rough drafts, which AI helped to structure. I made the decisions and I can explain every part of the system.

## Citations

If you use the data or the calibration model, please cite the original work.

```bibtex
@inproceedings{cioppa2022soccernet,
  title={SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos},
  author={Cioppa, Anthony and Giancola, Silvio and Deliege, Adrien and Kang, Le and Zhou, Xin and Cheng, Zhiyu and Ghanem, Bernard and Van Droogenbroeck, Marc},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3491--3502},
  year={2022}
}

@article{gutierrez4998149pnlcalib,
  title={Pnlcalib: Sports Field Registration Via Points and Lines Optimization},
  author={Guti{\'e}rrez-P{\'e}rez, Marc and Agudo, Antonio},
  journal={Available at SSRN 4998149}
}
```

More credits and licenses are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Acknowledgments

Thank you to **HCC** and to my capstone professor for their guidance and support throughout this project. Thanks also to the SoccerNet team for the dataset and to the PnLCalib authors for their open-source work.

## Author

**Jorge Peguero** · [LinkedIn](https://www.linkedin.com/in/jorge-felix-peguero-solis)

The code written for this project is under the MIT license (see [LICENSE](LICENSE)). Third-party components keep their own licenses.
