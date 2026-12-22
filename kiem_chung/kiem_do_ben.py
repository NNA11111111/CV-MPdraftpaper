# -*- coding: utf-8 -*-
"""Thử bẻ kết quả 'học lại lớp cuối': đổi chuẩn hóa, đổi C, xáo nhãn, số chiều hiệu dụng của đặc trưng."""
import sys, warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
Z = np.load("dac_trung_casia.npz")
yt, st, ye, ve = Z["train_y"], Z["train_sub"], Z["test_y"], Z["test_vid"]
u, inv, n = np.unique(ve, return_inverse=True, return_counts=True); ok = n >= 4
yv = np.array([ye[ve == a][0] for a in u])[ok]
def do(s, t=0):
    v = (np.bincount(inv, s) / n)[ok]; r = yv == 0
    auc = (rankdata(v)[r].sum() - r.sum() * (r.sum() + 1) / 2) / (r.sum() * (~r).sum())
    return 100 * auc, 50 * (v[~r] >= t).mean() + 50 * (v[r] < t).mean()
P = np.unique(st)
for ten in ("MAST_s100", "CleanAux_s100", "CE_s102"):
    E, F, w = Z[ten + "_train_e"], Z[ten + "_test_e"], Z[ten + "_test_z"]
    lam = np.linalg.eigvalsh(np.cov(F.T))[::-1]; p = lam / lam.sum()
    print(f"\n{ten}: thành phần lớn nhất chiếm {100*p[0]:.1f}% phương sai, số chiều hiệu dụng {1/(p**2).sum():.2f}, AUC gốc {do(w)[0]:.1f}")
    for ch in ("nguyên", "chuẩn hóa"):
        for C in (.0001, .01, 1, 100):
            r = []
            rng = np.random.default_rng(1)
            for _ in range(8):
                m = np.isin(st, rng.choice(P, 5, replace=False)); a, b = E[m], F
                if ch == "chuẩn hóa":
                    mu, sd = a.mean(0), a.std(0) + 1e-6; a, b = (a - mu) / sd, (b - mu) / sd
                r.append(do(LogisticRegression(C=C, max_iter=300, class_weight="balanced").fit(a, (yt[m] == 0).astype(int)).decision_function(b)))
            r = np.mean(r, 0); print(f"   5 người, đặc trưng {ch:10} C={C:<7}: AUC {r[0]:.1f} ACER {r[1]:.1f}")
    rng = np.random.default_rng(2); x = []
    for _ in range(5):
        m = np.isin(st, rng.choice(P, 5, replace=False)); y = rng.permutation((yt[m] == 0).astype(int))
        x.append(do(LogisticRegression(C=.01, max_iter=300, class_weight="balanced").fit(E[m], y).decision_function(F))[1])
    print(f"   đối chứng xáo nhãn: ACER {np.mean(x):.1f} (kỳ vọng khoảng 50)")
