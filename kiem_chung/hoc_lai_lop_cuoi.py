# -*- coding: utf-8 -*-
"""Thăm dò: học lại lớp cuối bằng ảnh thật + giả của n người ở nơi mới. Mạng 434 nghìn tham số giữ nguyên.
C = 0.01 đặt cố định từ đầu, không dò. Ngưỡng = 0 của hồi quy logistic cân bằng lớp, không chỉnh trên test."""
import sys
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
sys.stdout.reconfigure(encoding="utf-8")
Z = np.load("dac_trung_casia.npz")
yt, st, ye, ve = Z["train_y"], Z["train_sub"], Z["test_y"], Z["test_vid"]
u, inv, n = np.unique(ve, return_inverse=True, return_counts=True)
ok = n >= 4
yv = np.array([ye[ve == a][0] for a in u])[ok]
gom = lambda s: (np.bincount(inv, s) / n)[ok]
def do(s, t):
    v = gom(s); r = yv == 0
    auc = (rankdata(v)[r].sum() - r.sum() * (r.sum() + 1) / 2) / (r.sum() * (~r).sum())
    a, b = 100 * (v[~r] >= t).mean(), 100 * (v[r] < t).mean()
    return 100 * auc, a, b, (a + b) / 2
P = np.unique(st)
for ten in ("MAST_s100", "CleanAux_s100", "CE_s102"):
    E, F, z, w = Z[ten + "_train_e"], Z[ten + "_test_e"], Z[ten + "_train_z"], Z[ten + "_test_z"]
    print(ten)
    for k in (1, 2, 3, 5, 10, 20):
        rng = np.random.default_rng(0); A, B = [], []
        for _ in range(1 if k == 20 else 20):
            m = np.isin(st, rng.choice(P, k, replace=False))
            A.append(do(w, np.percentile(z[m & (yt == 0)], 20)))
            l = LogisticRegression(C=.01, max_iter=1000, class_weight="balanced").fit(E[m], (yt[m] == 0).astype(int))
            B.append(do(l.decision_function(F), 0))
        A, B = np.array(A), np.array(B)
        print(f"  {k:2d} người | chỉ chỉnh ngưỡng: AUC {A[:,0].mean():.1f} ACER {A[:,3].mean():5.1f} | học lại lớp cuối: AUC {B[:,0].mean():.1f} (thấp nhất {B[:,0].min():.1f}) APCER {B[:,1].mean():4.1f} BPCER {B[:,2].mean():4.1f} ACER {B[:,3].mean():5.1f} (cao nhất {B[:,3].max():.1f})", flush=True)
