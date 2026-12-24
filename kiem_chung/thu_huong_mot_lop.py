# -*- coding: utf-8 -*-
"""Thăm dò: giữ nguyên mạng, so đặc trưng 128 chiều với mẫu người thật ở nơi mới (một lớp), và gộp với điểm gốc.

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


D = sys.argv[1]
from sklearn.metrics import roc_auc_score
torch.set_num_threads(6)
dl = {}
for tap in ("train", "test"):
    d = pd.read_csv(f"{D}/f_MAST_s100_{tap}.csv").dropna(subset=["pad_score", "bbox_xyxy"]).reset_index(drop=True)
    X = np.stack([cat_mat(cv2.imdecode(np.fromfile(os.path.join(ANH, p.split("/casiafasd/")[1]), np.uint8), 1), json.loads(b)).transpose(2, 0, 1) for p, b in zip(d.image_path, d.bbox_xyxy)])
    dl[tap] = (torch.from_numpy(X).float().div_(255), d)


def nap(ten):
    ck = torch.load(os.path.join(G, "du_lieu", "checkpoint", ten + ".pth"), map_location="cpu", weights_only=True)
    sd = ck.get("model", ck.get("state_dict", ck))
    return {k: v for k, v in sd.items() if not k.startswith(("spoof_type", "lighting", "attributes"))}


def mang(sd):
    n = Net().eval()
    n.load_state_dict(sd)
    return n


def bn(net, X, a):
    """Trộn thống kê BN cũ với thống kê tính trên ảnh nơi mới, tỷ lệ a."""
    m = [x for x in net.modules() if isinstance(x, (nn.BatchNorm2d, nn.BatchNorm1d))]
    cu = [(x.running_mean.clone(), x.running_var.clone()) for x in m]
    for x in m:
        x.reset_running_stats(); x.momentum = None; x.train()
    with torch.no_grad():
        for q in X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))].split(256):
            if len(q) > 32:
                net(q)
    for x, (mu, va) in zip(m, cu):
        x.eval(); x.running_mean.mul_(a).add_(mu * (1 - a)); x.running_var.mul_(a).add_(va * (1 - a))
    return net


def cham(net):
    o = {}
    for tap, (X, d) in dl.items():
        with torch.no_grad():
            z = torch.cat([net(q) for q in X.split(256)]).numpy()
        g = d.assign(s=z[:, 0] - z[:, 1]).groupby("video_id").agg(s=("s", "mean"), n=("s", "size"), y=("binary_label", "first"))
        o[tap] = g[g.n >= 4]
    a, b = o["train"], o["test"]
    t = np.percentile(a.s[a.y == 0], 20)
    ap, bp = 100 * (b.s[b.y == 1] >= t).mean(), 100 * (b.s[b.y == 0] < t).mean()
    return f"AUC {100*roc_auc_score(b.y == 0, b.s):.2f} | ngưỡng P1: APCER {ap:.1f} BPCER {bp:.1f} ACER {(ap+bp)/2:.1f}"



from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression


def gom(d, s):
    g = d.assign(s=s).groupby("video_id").agg(s=("s", "mean"), n=("s", "size"), y=("binary_label", "first"))
    return g[g.n >= 4]


def in_kq(ten, str_, ste):
    a, b = gom(dl["train"][1], str_), gom(dl["test"][1], ste)
    t = np.percentile(a.s[a.y == 0], 20)
    ap, bp = 100 * (b.s[b.y == 1] >= t).mean(), 100 * (b.s[b.y == 0] < t).mean()
    print(f"   {ten:42} AUC {100*roc_auc_score(b.y == 0, b.s):6.2f} | APCER {ap:5.1f} BPCER {bp:5.1f} ACER {(ap+bp)/2:5.1f}", flush=True)


for ten in ("MAST_s100", "CleanAux_s100", "CE_s102"):
    net = mang(nap(ten)); e, z = {}, {}
    for tap, (X, _) in dl.items():
        with torch.no_grad():
            q = torch.cat([net.trunk(x) for x in X.split(256)])
            l = net.pad_head(q).numpy()
        e[tap], z[tap] = q.numpy(), l[:, 0] - l[:, 1]
    r = (dl["train"][1].binary_label == 0).to_numpy()
    print(ten, flush=True)
    in_kq("mạng gốc", z["train"], z["test"])
    lw = LedoitWolf().fit(e["train"][r])
    m = {k: -np.sqrt(lw.mahalanobis(v)) for k, v in e.items()}
    in_kq("Mahalanobis tới người thật nơi mới", m["train"], m["test"])
    c = e["train"][r].mean(0); c /= np.linalg.norm(c)
    cs = {k: v @ c / np.linalg.norm(v, axis=1) for k, v in e.items()}
    in_kq("cosine tới người thật nơi mới", cs["train"], cs["test"])
    zn = lambda d: {k: (v - d["train"][r].mean()) / d["train"][r].std() for k, v in d.items()}
    zz, mm, cc = zn(z), zn(m), zn(cs)
    in_kq("mạng gốc + Mahalanobis", zz["train"] + mm["train"], zz["test"] + mm["test"])
    in_kq("mạng gốc + cosine", zz["train"] + cc["train"], zz["test"] + cc["test"])
    lr = LogisticRegression(C=.01, max_iter=2000, class_weight="balanced").fit(e["train"], r.astype(int))
    in_kq("trần trên: học lại đầu ra, có mẫu giả", lr.decision_function(e["train"]), lr.decision_function(e["test"]))
