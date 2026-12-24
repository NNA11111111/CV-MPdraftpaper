# -*- coding: utf-8 -*-
"""Mạng MiniFASNetV2, hàm cắt mặt và nạp checkpoint dùng chung cho các script kiểm chứng.

Dùng lại khung mặt (bbox) đã lưu trong frame_predictions.csv nên không cần bộ phát hiện SCRFD.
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
    """Cùng hình học với hàm mini_crop_bgr trong notebook huấn luyện."""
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




def nap(ten):
    ck = torch.load(os.path.join(G, "du_lieu", "checkpoint", ten + ".pth"), map_location="cpu", weights_only=True)
    sd = ck.get("model", ck.get("state_dict", ck))
    n = Net().eval()
    n.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("spoof_type", "lighting", "attributes"))}, strict=True)
    return n


LUOT = [("CE", s) for s in (100, 101, 102, 105)] + [("CleanAux", s) for s in (100, 101, 102)] + [("WBST", s) for s in (100, 101, 102)] \
    + [("NoGate", s) for s in (100, 101, 105)] + [("MAST", s) for s in (100, 101, 102, 105)]


def dac_trung(net, X):
    """Trả về đặc trưng 128 chiều và điểm d = z_real - z_attack. X: uint8 NCHW."""
    e, z = [], []
    with torch.inference_mode():
        for i in range(0, len(X), 256):
            q = net.trunk(torch.from_numpy(X[i:i + 256]).float().div_(255))
            l = net.pad_head(q)
            e.append(q.numpy()); z.append((l[:, 0] - l[:, 1]).numpy())
    return np.concatenate(e), np.concatenate(z)
