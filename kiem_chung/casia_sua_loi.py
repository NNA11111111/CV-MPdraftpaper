# -*- coding: utf-8 -*-
"""Tính lại CASIA-FASD sau khi bỏ bước 'khử trùng' sai.

Bài gộp train và test theo (video_id, frame_index). Nhưng người số N ở train và người số N ở
test là hai người khác nhau, nên cách gộp đó trộn khung hình của hai người vào một video.
Ở đây tách đúng: test = 30 người, train = 20 người, tất cả = 50 người.

Chạy:  python casia_sua_loi.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifact_goc")
TEN = {"CE_CLEAN": "CE-only", "R7_SC_NOGATE": "Không gate", "R7_SC_FULL": "MAST-PAD",
       "P3_SF": "WBST", "C_FULL": "Clean+Aux"}
R = {}
for f in glob.glob(D + "/*__video_predictions.csv"):
    b = os.path.basename(f)
    v = next(TEN[k] for k in TEN if k in b)
    s = next((x for x in ("101", "102", "105") if "crop15_s" + x in b), None) or next(x for x in ("100", "101", "102", "105") if "s" + x + "__" in b)
    sp = next(x for x in ("train", "test", "combined") if f"__{x}__video" in b)
    d = pd.read_csv(f)
    R[v, int(s), sp] = d[d.scorable.astype(bool) & (d.valid_frames >= 4) & d.video_score.notna()]


def auc(d):
    return 100 * roc_auc_score(d.binary_label == 0, d.video_score)


def gop(v, s):
    return pd.concat([R[v, s, "train"].assign(subject_id=lambda d: "tr" + d.subject_id.astype(str)),
                      R[v, s, "test"].assign(subject_id=lambda d: "te" + d.subject_id.astype(str))])


def nguong(d):
    """Ngưỡng có ACER thấp nhất (chỉ dùng trên train)."""
    x = np.sort(d.video_score.unique())
    c = np.r_[x[0] - 1, (x[1:] + x[:-1]) / 2, x[-1] + 1]
    return c[int(np.argmin([loi(d, t)[2] for t in c]))]


def loi(d, t):
    p = d.video_score >= t
    a, b = 100 * p[d.binary_label == 1].mean(), 100 * (~p[d.binary_label == 0]).mean()
    return a, b, (a + b) / 2


A = {}
print(f"{'':12}seed | cách của bài | TEST 30 người | CẢ 50 người | test, ngưỡng nguồn (APCER/BPCER/ACER) | test, ngưỡng chỉnh trên train")
for v in ("CE-only", "Clean+Aux", "WBST", "Không gate", "MAST-PAD"):
    for s in (100, 101, 102, 105):
        if (v, s, "test") not in R:
            continue
        te, tr = R[v, s, "test"], R[v, s, "train"]
        n, c = loi(te, te.threshold.iloc[0]), loi(te, nguong(tr))
        A[v, s] = np.array([auc(R[v, s, "combined"]), auc(te), auc(gop(v, s)), n[2], c[2], c[0], c[1]])
        print(f"{v:12}{s} | {A[v,s][0]:6.2f} | {A[v,s][1]:6.2f} | {A[v,s][2]:6.2f} | {n[0]:5.2f}/{n[1]:5.2f}/{n[2]:5.2f} | {c[0]:5.2f}/{c[1]:5.2f}/{c[2]:5.2f}")
k = ("MAST-PAD", 100)
print("số video test/50 người:", len(R[k + ("test",)]), len(gop(*k)), "| người:", gop(*k).subject_id.nunique())

COT = ["AUC cách của bài", "AUC test 30 người", "AUC cả 50 người", "ACER test ngưỡng nguồn", "ACER test ngưỡng chỉnh"]
print("\nTrung bình ± SD, seed 100/101/102")
for v in ("CE-only", "Clean+Aux", "WBST", "MAST-PAD"):
    M = np.array([A[v, s] for s in (100, 101, 102)])
    print(f"{v:12}" + " | ".join(f"{c}: {M[:, i].mean():.2f}±{M[:, i].std(ddof=1):.2f}" for i, c in enumerate(COT)))


def cap(a, b, ss):
    print(f"\n{a} - {b}, seed {ss}")
    X = np.array([A[a, s] - A[b, s] for s in ss])
    for i, c in enumerate(COT):
        d = X[:, i]
        print(f"  {c:26}: {d.mean():+.2f} ± {d.std(ddof=1):.2f} (p={stats.ttest_1samp(d, 0).pvalue:.3f}) từng seed {d.round(2).tolist()}")


cap("MAST-PAD", "Clean+Aux", (100, 101, 102))
cap("WBST", "Clean+Aux", (100, 101, 102))
cap("MAST-PAD", "WBST", (100, 101, 102))
cap("MAST-PAD", "Không gate", (100, 101, 105))
cap("Clean+Aux", "CE-only", (100, 101, 102))
cap("MAST-PAD", "CE-only", (100, 101, 102, 105))
cap("WBST", "CE-only", (100, 101, 102))
