# Third-party components and credits

SoccerVision is built on the work of others. This file lists what is used, where it comes from and under which terms. This is not legal advice; if you redistribute or deploy a modified version, check each license yourself.

## Datasets

| Resource | Use in this project | Terms |
|---|---|---|
| **SoccerNet-Tracking** (Cioppa et al., CVPR 2022) | Training, validation and test data for the detector and the tracker (converted from MOT20 to YOLO format). | Subject to the SoccerNet terms. **No SoccerNet videos, frames or annotations are included in this repository.** |
| **Soccer field keypoints detection** (Roboflow Universe, `soccer-pitch-u7hw9`) | Used in an early keypoints experiment that was later replaced by PnLCalib. | Subject to the license shown on the dataset page. Not redistributed. |
| Broadcast match clips used for the demo and evaluation | Testing the full pipeline. | Copyrighted by their owners. Not included here; only derived screenshots and 2D renders are shown. |

## Code and models

| Component | Use | License |
|---|---|---|
| **PnLCalib** (Gutiérrez-Pérez and Agudo), https://github.com/mguti97/PnLCalib | Camera calibration and homography. Code in `src/pnlcalib/` is unmodified third-party code; its license file is kept there. Weights `MV_kp` and `MV_lines` are downloaded from the authors. | GPL-2.0 (see `src/pnlcalib/LICENSE`) |
| **Ultralytics YOLOv8** | Object detection, training and the BoT-SORT tracking interface. | AGPL-3.0 |
| **BoT-SORT** (Aharon et al., 2022) | Multi-object tracking, used through Ultralytics. | MIT |
| **PyTorch / torchvision** | Deep learning runtime. | BSD-style |
| **OpenCV** | Video, color conversion and drawing. | Apache-2.0 |
| **scikit-learn** | KMeans for team clustering. | BSD-3-Clause |
| **NumPy / pandas / SciPy** | Data handling and math. | BSD-3-Clause |
| **Streamlit** | The web app. | Apache-2.0 |
| **imageio-ffmpeg** | Writing the 2D video. | BSD-2-Clause |
| **google-genai** | Calls the Gemini API for the match report. | Apache-2.0 (the API itself is under Google's terms of service) |
| **Hugging Face Spaces** | Hosting (Docker Space). | Hugging Face terms of service |

The fine-tuned detector weights (`YOLOtracking.pt` and the small variant) were trained by me from Ultralytics YOLOv8 weights on SoccerNet-Tracking data, so they are subject to the licenses above.

## About the project license

The code I wrote for this project (`app.py` and `src/` except `src/pnlcalib/`) is released under the MIT license in [LICENSE](LICENSE). Components marked GPL-2.0 or AGPL-3.0 keep their own terms. If you want to build on SoccerVision commercially, review those terms first.

## Citations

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

## Acknowledgments

Thank you to HCC and to my capstone professor for their guidance and support, and to the SoccerNet and PnLCalib authors for sharing their work openly.
