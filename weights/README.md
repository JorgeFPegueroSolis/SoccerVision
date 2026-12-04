# Model weights

The weights are not stored in this repository (GitHub blocks files over 100 MB). Download them and place them in this folder with these exact names.

## Detectors (trained by me on SoccerNet-Tracking)

| File name | Model | Download |
|---|---|---|
| `YOLOtracking.pt` | Fine-tuned YOLOv8 medium, used at 640 px (default detector) | [Google Drive](https://drive.google.com/file/d/1mo7-KgiAHrSC0NofsKIxRGZMDrk-xNns/view?usp=drive_link) |
| `YOLOtracking_small1280.pt` | Fine-tuned YOLOv8 small, used at 1280 px (optional detector in the app) | [Google Drive](https://drive.google.com/file/d/1gjvB5tfyIDBl34l7GSvrzzq4PRQau-P1/view?usp=drive_link) |

Only `YOLOtracking.pt` is needed for the default setup.

## Pitch calibration (PnLCalib)

| File name | Source |
|---|---|
| `MV_kp` | Keypoints network of PnLCalib (about 265 MB) |
| `MV_lines` | Lines network of PnLCalib (about 265 MB) |

Download both from the PnLCalib authors: https://github.com/mguti97/PnLCalib (follow the weights links in their README). Do not rename them.

## Expected layout

```
weights/
├── YOLOtracking.pt
├── YOLOtracking_small1280.pt   (optional)
├── MV_kp
├── MV_lines
└── botsort.yaml                (tracker configuration)
```

`botsort.yaml` (tracker configuration) is already included in the repository.
