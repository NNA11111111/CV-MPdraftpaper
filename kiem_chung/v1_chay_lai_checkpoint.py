# -*- coding: utf-8 -*-
"""V1: chạy lại 3 checkpoint trên ảnh CASIA gốc, so từng khung hình với điểm nhóm đã lưu.

Dùng lại khung mặt (bbox) đã lưu trong frame_predictions.csv nên không cần bộ phát hiện SCRFD.
Chạy:  python v1_chay_lai_checkpoint.py <thư mục chứa f_<tên>_<train|test>.csv>
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")
G = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANH = os.path.join(G, "du_lieu", "casia")
KEEP = [32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 231, 231, 128, 231, 231, 128, 52, 52, 128,
        26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26, 128, 308, 308, 128, 26, 26, 128, 26, 26, 128, 512, 512]


class CB(nn.Module):
    def __init__(s, i, o, k=1, st=1, p=0, g=1, act=True):
        super().__init__()
        s.conv, s.bn = nn.Conv2d(i, o, k, st, p, groups=g, bias=False), nn.BatchNorm2d(o)
        if act:
            s.prelu = nn.PReLU(o)

    def forward(s, x):
        x = s.bn(s.conv(x))
        return s.prelu(x) if hasattr(s, "prelu") else x


class DW(nn.Module):
    def __init__(s, a, b, c, d, st=1, res=True):
        super().__init__()
        s.conv, s.conv_dw, s.project, s.res = CB(a, b), CB(b, c, 3, st, 1, c), CB(c, d, act=False), res

    def forward(s, x):
        y = s.project(s.conv_dw(s.conv(x)))
        return x + y if s.res else y


class Res(nn.Module):
    def __init__(s, i0, n):
        super().__init__()
        s.model = nn.Sequential(*[DW(*KEEP[i0 + 3 * i:i0 + 4 + 3 * i]) for i in range(n)])

    def forward(s, x):
        return s.model(x)


class Trunk(nn.Module):
    def __init__(s):
        super().__init__()
        k = KEEP
        s.conv1, s.conv2_dw = CB(3, k[0], 3, 2, 1), CB(k[0], k[1], 3, 1, 1, k[1])
        s.conv_23, s.conv_3 = DW(*k[1:5], 2, False), Res(4, 4)
        s.conv_34, s.conv_4 = DW(*k[16:20], 2, False), Res(19, 6)
        s.conv_45, s.conv_5 = DW(*k[37:41], 2, False), Res(40, 2)
        s.conv_6_sep, s.conv_6_dw = CB(k[46], k[47]), CB(k[47], k[48], 5, 1, 0, k[48], act=False)
        s.linear, s.bn = nn.Linear(512, 128, bias=False), nn.BatchNorm1d(128)

    def forward(s, x):
        for m in (s.conv1, s.conv2_dw, s.conv_23, s.conv_3, s.conv_34, s.conv_4, s.conv_45, s.conv_5, s.conv_6_sep, s.conv_6_dw):
            x = m(x)
        return s.bn(s.linear(x.flatten(1)))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.trunk, s.pad_head = Trunk(), nn.Linear(128, 2)

    def forward(s, x):
        return s.pad_head(s.trunk(x))


def cat_mat(im, box, scale=1.5):
    """Cùng hình học với hàm mini_crop_bgr trong notebook của nhóm."""
    H, W = im.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    u = min((H - 1) / h, (W - 1) / w, scale)
    cx, cy, nw, nh = w / 2 + x1, h / 2 + y1, w * u, h * u
    l, t, r, b = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
    if l < 0:
        r, l = r - l, 0
    if t < 0:
        b, t = b - t, 0
    if r > W - 1:
        l, r = l - (r - W + 1), W - 1
    if b > H - 1:
        t, b = t - (b - H + 1), H - 1
    l, t, r, b = map(int, (l, t, r, b))
    return cv2.resize(im[t:b + 1, l:r + 1], (80, 80))


D = sys.argv[1]
torch.set_num_threads(6)
cache = {}
for ten in ("MAST_s100", "CleanAux_s100", "CE_s102"):
    ck = torch.load(os.path.join(G, "du_lieu", "checkpoint", ten + ".pth"), map_location="cpu", weights_only=True)
    sd = ck.get("model", ck.get("state_dict", ck))
    net = Net().eval()
    kq = net.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("spoof_type", "lighting", "attributes"))}, strict=True)
    for tap in ("train", "test"):
        d = pd.read_csv(f"{D}/f_{ten}_{tap}.csv").dropna(subset=["pad_score", "bbox_xyxy"]).reset_index(drop=True)
        if tap not in cache:
            X, thieu = [], 0
            for p, b in zip(d.image_path, d.bbox_xyxy):
                f = os.path.join(ANH, p.split("/casiafasd/")[1])
                im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
                X.append(cat_mat(im, json.loads(b)).transpose(2, 0, 1))
            cache[tap] = (torch.from_numpy(np.stack(X)).float().div_(255), d.image_path.tolist())
        X, P = cache[tap]
        assert P == d.image_path.tolist()
        with torch.no_grad():
            z = torch.cat([net(x) for x in X.split(256)]).numpy()
        s, cu = z[:, 0] - z[:, 1], d.pad_score.to_numpy()
        e = np.abs(s - cu)
        t = d.threshold.iloc[0]
        print(f"{ten:14}{tap:6} {len(d)} khung | lệch trung vị {np.median(e):.4f}, 99% {np.percentile(e, 99):.4f}, lớn nhất {e.max():.4f} logit "
              f"| tương quan {np.corrcoef(s, cu)[0, 1]:.6f} | đổi quyết định {int(((s >= t) != (cu >= t)).sum())} khung")
