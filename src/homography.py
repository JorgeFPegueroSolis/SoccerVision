"""
Step 3 of the pipeline: PnLCalib homography -> pitch coordinates (meters).

For every frame PnLCalib estimates the camera; from it we keep the homography
H (3x3) that maps image pixels -> pitch meters, with our pitch convention:
x = 0..105 along the length, y = 0..68 along the width, (0, 0) = top-left corner,
near touchline (bottom of the video) at y = 68.

Adds pitch_x, pitch_y to tracks.parquet (NaN where calibration failed or the
point falls outside the pitch).

Usage (from the project folder):
    python src/homography.py data/runs/clip data/clip.mp4
    python src/homography.py data/runs/clip data/clip.mp4 --stride 10 --no-refine   (faster)
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

PITCH_LENGTH, PITCH_WIDTH = 105, 68
PNLCALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pnlcalib")

# PnLCalib's pitch origin is the center; ours is the top-left corner
CENTER_TO_CORNER = np.array([[1, 0, -PITCH_LENGTH / 2],
                             [0, 1, -PITCH_WIDTH / 2],
                             [0, 0, 1.0]])


class PnLCalib:
    """Loads the two PnLCalib networks once and returns a homography per frame."""

    def __init__(self, weights_dir="weights", device=None, kp_threshold=0.3434, line_threshold=0.7867):
        import torch
        import yaml
        import torchvision.transforms as T

        if PNLCALIB_DIR not in sys.path:
            sys.path.append(PNLCALIB_DIR)
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = yaml.safe_load(open(os.path.join(PNLCALIB_DIR, "config", "hrnetv2_w48.yaml")))
        cfg_l = yaml.safe_load(open(os.path.join(PNLCALIB_DIR, "config", "hrnetv2_w48_l.yaml")))

        self.model_kp = get_cls_net(cfg)
        self.model_kp.load_state_dict(torch.load(os.path.join(weights_dir, "MV_kp"), map_location=self.device))
        self.model_kp.to(self.device).eval()

        self.model_l = get_cls_net_l(cfg_l)
        self.model_l.load_state_dict(torch.load(os.path.join(weights_dir, "MV_lines"), map_location=self.device))
        self.model_l.to(self.device).eval()

        self.resize = T.Resize((540, 960))          # the networks expect 960x540
        self.kp_threshold, self.line_threshold = kp_threshold, line_threshold

    def new_calibrator(self, width, height):
        from utils.utils_calib import FramebyFrameCalib
        return FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)

    def homography(self, frame, cam, refine=True):
        """Image pixels -> pitch meters (PnLCalib's centered convention), or None."""
        import torchvision.transforms.functional as F
        from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool,
                                         get_keypoints_from_heatmap_batch_maxpool_l,
                                         complete_keypoints, coords_to_dict)

        img = F.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        img = self.resize(img).to(self.device)
        with self.torch.no_grad():
            heat_kp = self.model_kp(img)
            heat_l = self.model_l(img)

        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(heat_kp[:, :-1]),
                            threshold=self.kp_threshold)
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(heat_l[:, :-1]),
                            threshold=self.line_threshold)
        kp, ln = complete_keypoints(kp[0], ln[0], w=960, h=540, normalize=True)

        cam.update(kp, ln)
        params = cam.heuristic_voting(refine_lines=refine)
        if params is None:
            return None

        c = params["cam_params"]
        K = np.array([[c["x_focal_length"], 0, c["principal_point"][0]],
                      [0, c["y_focal_length"], c["principal_point"][1]],
                      [0, 0, 1]])
        R = np.array(c["rotation_matrix"])
        pos = np.array(c["position_meters"])
        P = K @ R @ np.hstack([np.eye(3), -pos[:, None]])       # 3x4 camera projection
        H_pitch_to_img = P[:, [0, 1, 3]] @ CENTER_TO_CORNER      # ground plane (z = 0)
        try:
            return np.linalg.inv(H_pitch_to_img)
        except np.linalg.LinAlgError:
            return None


def compute_homographies(video_path, weights_dir="weights", stride=5, refine=True, progress=None):
    """One homography per frame, shape (n_frames, 3, 3). NaN where calibration failed.

    Calibrates every `stride`-th frame; the frames in between reuse that result
    (the broadcast camera moves slowly, so this is ~stride times faster).
    """
    calib = PnLCalib(weights_dir)
    cap = cv2.VideoCapture(video_path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cam = calib.new_calibrator(w, h)

    key_H, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            H = calib.homography(frame, cam, refine)
            key_H.append(H if H is not None else np.full((3, 3), np.nan))
        i += 1
        if progress:
            progress(i, total)
    cap.release()

    H_all = np.stack([key_H[k // stride] for k in range(i)])
    return orient(H_all, w, h)


def apply_h(H, x, y):
    p = H @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def orient(H_all, width, height):
    """Make the near touchline (bottom of the video) y = 68, like a TV view.

    PnLCalib's y axis may point either way; if the bottom of the image projects to a
    smaller y than the middle of the image, mirror y (y -> 68 - y) for all frames.
    """
    diffs = []
    for H in H_all[::10]:
        if np.isnan(H).any():
            continue
        _, y_bottom = apply_h(H, width / 2, height - 1)
        _, y_middle = apply_h(H, width / 2, height / 2)
        diffs.append(y_bottom - y_middle)
    if diffs and np.median(diffs) < 0:
        flip = np.array([[1, 0, 0], [0, -1, PITCH_WIDTH], [0, 0, 1.0]])
        H_all = np.einsum("ij,njk->nik", flip, H_all)
    return H_all


def add_pitch_coords(df, H_all, margin=3.0):
    """Adds pitch_x, pitch_y (meters). Players: bottom-center of the box (the feet).
    Ball: box center. Points more than `margin` m outside the pitch become NaN."""
    df = df.copy()
    is_ball = (df.class_id == 0).to_numpy()
    px = (df.x + df.w / 2).to_numpy()
    py = np.where(is_ball, df.y + df.h / 2, df.y + df.h)

    H = H_all[df.frame_id.to_numpy()]
    p = np.einsum("nij,nj->ni", H, np.stack([px, py, np.ones(len(df))], axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]

    outside = ((x < -margin) | (x > PITCH_LENGTH + margin) |
               (y < -margin) | (y > PITCH_WIDTH + margin))
    x[outside], y[outside] = np.nan, np.nan
    df["pitch_x"], df["pitch_y"] = x, y
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("video")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--no-refine", action="store_true", help="faster, slightly less accurate")
    a = ap.parse_args()

    def show(done, total):
        if done % 50 == 0 or done == total:
            print(f"\r{done}/{total} frames", end="", flush=True)

    H_all = compute_homographies(a.video, stride=a.stride, refine=not a.no_refine, progress=show)
    np.save(os.path.join(a.run_dir, "homographies.npy"), H_all)

    path = os.path.join(a.run_dir, "tracks.parquet")
    df = add_pitch_coords(pd.read_parquet(path), H_all)
    df.to_parquet(path, index=False)

    ok = 100 * np.mean(~np.isnan(H_all[:, 0, 0]))
    players = df[df.class_id == 1]
    print(f"\nCalibrated frames: {ok:.1f}%")
    print(f"Player rows with pitch coordinates: {100 * players.pitch_x.notna().mean():.1f}%")
    print(players[["pitch_x", "pitch_y"]].describe().round(1))
