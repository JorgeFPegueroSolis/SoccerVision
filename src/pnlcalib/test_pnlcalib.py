import sys, yaml, torch
sys.path.append("src/pnlcalib")

from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib
from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l, complete_keypoints, coords_to_dict)

cfg   = yaml.safe_load(open("src/pnlcalib/config/hrnetv2_w48.yaml"))
cfg_l = yaml.safe_load(open("src/pnlcalib/config/hrnetv2_w48_l.yaml"))

model_kp = get_cls_net(cfg)
model_kp.load_state_dict(torch.load("weights/MV_kp", map_location="cpu"))
model_l = get_cls_net_l(cfg_l)
model_l.load_state_dict(torch.load("weights/MV_lines", map_location="cpu"))

print("PnLCalib OK")