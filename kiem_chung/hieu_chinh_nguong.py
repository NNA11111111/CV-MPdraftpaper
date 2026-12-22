# -*- coding: utf-8 -*-
"""Chỉnh ngưỡng trên một ít người của miền đích giúp được bao nhiêu, so với đổi cách huấn luyện?

CASIA: chỉnh trên train (20 người), chấm trên test (30 người khác).
LCC  : chỉnh trên development (25 người), chấm trên evaluation (100 người khác).
Không huấn luyện lại gì, chỉ dùng dự đoán đã lưu của nhóm.

Chạy:  python hieu_chinh_nguong.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__))
TEN = {"CE_CLEAN": "CE-only", "R7_SC_NOGATE": "Không gate", "R7_SC_FULL": "MAST-PAD",
       "P3_SF": "WBST", "C_FULL": "Clean+Aux"}


def ten_seed(f):
    b = os.path.basename(f)
    v = next(TEN[k] for k in TEN if k in b)
    s = next((x for x in ("101", "102", "105") if "crop15_s" + x in b), None) or next(x for x in ("100", "101", "102", "105") if "s" + x + "__" in b)
    return v, int(s)


def nguong(y, x):
    """Ngưỡng có ACER thấp nhất; y = 1 là người thật."""
    o = np.argsort(x, kind="mergesort")
    x, y = x[o], y[o]
    k = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
    r, a = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(1 - y)]
    acer = (r[k] / y.sum() + 1 - a[k] / (1 - y).sum()) / 2
    j = k[int(np.argmin(acer))]
    return x[0] - 1 if j == 0 else x[-1] + 1 if j == len(x) else (x[j - 1] + x[j]) / 2


def loi(y, x, t):
    p = x >= t
    a, b = 100 * p[y == 0].mean(), 100 * (~p[y == 1]).mean()
    return a, b, (a + b) / 2


C, L = {}, {}
for f in glob.glob(H + "/artifact_goc/*__video_predictions.csv"):
    if "combined" in f:
        continue
    d = pd.read_csv(f)
    d = d[d.scorable.astype(bool) & (d.valid_frames >= 4) & d.video_score.notna()]
    C[ten_seed(f) + ("train" if "__train__" in f else "test",)] = d
for f in glob.glob(H + "/du_doan_lcc/*.csv"):
    d = pd.read_csv(f)
    d = d[d.usable_for_pad.astype(bool) & d.pad_logit_score.notna()]
    L[ten_seed(f) + ("dev" if "development" in f else "eval",)] = d

rows = []
for ten, bo, chinh, cham in (("CASIA", C, "train", "test"), ("LCC", L, "dev", "eval")):
    for v, s in sorted({k[:2] for k in bo}):
        a, b = bo[v, s, chinh], bo[v, s, cham]
        if ten == "CASIA":
            ya, xa, yb, xb, t0 = 1 - a.binary_label.to_numpy(), a.video_score.to_numpy(), 1 - b.binary_label.to_numpy(), b.video_score.to_numpy(), b.threshold.iloc[0]
        else:
            nh = "label"
            ya, xa, yb, xb, t0 = (a[nh] == 0).astype(int).to_numpy(), a.pad_logit_score.to_numpy(), (b[nh] == 0).astype(int).to_numpy(), b.pad_logit_score.to_numpy(), b.locked_threshold.iloc[0]
        rows.append((ten, v, s, *loi(yb, xb, t0), *loi(yb, xb, nguong(ya, xa)), len(yb), int(yb.sum())))
T = pd.DataFrame(rows, columns=["tap", "ph", "seed", "A0", "B0", "E0", "A1", "B1", "E1", "n", "that"])
for ten in ("CASIA", "LCC"):
    d = T[T.tap == ten]
    print(f"\n=== {ten}: {len(d)} lượt, {d.n.iloc[0]} mẫu chấm ({d.that.iloc[0]} thật) ===")
    print(f"Ngưỡng nguồn    : APCER {d.A0.mean():5.2f} BPCER {d.B0.mean():5.2f} ACER {d.E0.mean():5.2f} ± {d.E0.std():.2f}")
    print(f"Ngưỡng chỉnh    : APCER {d.A1.mean():5.2f} BPCER {d.B1.mean():5.2f} ACER {d.E1.mean():5.2f} ± {d.E1.std():.2f}")
    g = d.E0 - d.E1
    print(f"Mức giảm ACER   : {g.mean():.2f} ± {g.std():.2f} | nhỏ nhất {g.min():.2f}, lớn nhất {g.max():.2f} | số lượt giảm {int((g > 0).sum())}/{len(g)}")
    m = d[d.seed.isin([100, 101, 102])].groupby("ph").agg(E0=("E0", "mean"), E1=("E1", "mean"), n=("E0", "size"))
    m = m[m.n == 3]
    print(m.round(2).to_string())
    print(f"Chênh lệch lớn nhất giữa các CÁCH HUẤN LUYỆN: {m.E0.max()-m.E0.min():.2f} (ngưỡng nguồn), {m.E1.max()-m.E1.min():.2f} (ngưỡng chỉnh)")
    ps = d.groupby("seed").apply(lambda q: (q.E0 - q.E1).mean(), include_groups=False)
    print("Mức giảm trung bình theo seed:", ps.round(2).to_dict(), f"p={stats.ttest_1samp(ps, 0).pvalue:.4f}")

print("\n=== CASIA: cần bao nhiêu người để chỉnh ngưỡng? (200 lần chọn ngẫu nhiên, mọi lượt) ===")
rng = np.random.default_rng(0)
base = T[T.tap == "CASIA"].E0.mean()
for n in (1, 2, 3, 5, 10, 20):
    e = []
    for v, s in sorted({k[:2] for k in C}):
        a, b = C[v, s, "train"], C[v, s, "test"]
        u = a.subject_id.unique()
        yb, xb = 1 - b.binary_label.to_numpy(), b.video_score.to_numpy()
        for _ in range(1 if n == 20 else 200):
            q = a[a.subject_id.isin(rng.choice(u, n, replace=False))]
            y = 1 - q.binary_label.to_numpy()
            if 0 < y.sum() < len(y):
                e.append(loi(yb, xb, nguong(y, q.video_score.to_numpy()))[2])
    print(f"  {n:2d} người: ACER {np.mean(e):.2f} (5%-95%: {np.percentile(e,5):.1f}-{np.percentile(e,95):.1f}) | so với ngưỡng nguồn {np.mean(e)-base:+.2f} | tệ hơn ngưỡng nguồn {100*np.mean(np.array(e)>base):.1f}% số lần")

print("\n=== Chỉnh ngưỡng CHỈ BẰNG ẢNH NGƯỜI THẬT (không cần mẫu tấn công) và có ràng buộc APCER ===")
for ten, bo, chinh, cham in (("CASIA", C, "train", "test"), ("LCC", L, "dev", "eval")):
    kq = {}
    for v, s in sorted({k[:2] for k in bo}):
        a, b = bo[v, s, chinh], bo[v, s, cham]
        if ten == "CASIA":
            ra, ga = a[a.binary_label == 0].video_score, a[a.binary_label == 1].video_score
            yb, xb = 1 - b.binary_label.to_numpy(), b.video_score.to_numpy()
        else:
            ra, ga = a[a.label == 0].pad_logit_score, a[a.label == 1].pad_logit_score
            yb, xb = (b.label == 0).astype(int).to_numpy(), b.pad_logit_score.to_numpy()
        for q in (5, 10, 20, 30):
            kq.setdefault(f"chỉ người thật, BPCER mục tiêu {q:2d}%", []).append(loi(yb, xb, np.percentile(ra, q)))
        for q in (5, 10):
            kq.setdefault(f"có mẫu tấn công, APCER mục tiêu {q:2d}%", []).append(loi(yb, xb, np.percentile(ga, 100 - q)))
    d0 = T[T.tap == ten]
    print(f"{ten}: ngưỡng nguồn APCER {d0.A0.mean():.1f} BPCER {d0.B0.mean():.1f} ACER {d0.E0.mean():.1f}")
    for k, x in kq.items():
        x = np.array(x)
        print(f"  {k}: APCER {x[:,0].mean():5.1f} BPCER {x[:,1].mean():5.1f} ACER {x[:,2].mean():5.1f} | giảm ở {int((x[:,2] < d0.E0.to_numpy()).sum())}/{len(x)} lượt")

print("\n=== CASIA test theo kiểu tấn công (trung bình 17 lượt): APCER ngưỡng nguồn -> ngưỡng chỉnh ===")
g = []
for v, s in sorted({k[:2] for k in C}):
    a, b = C[v, s, "train"], C[v, s, "test"]
    t1 = nguong(1 - a.binary_label.to_numpy(), a.video_score.to_numpy())
    q = b[b.binary_label == 1]
    g.append(q.assign(o=100.0 * (q.video_score >= q.threshold), m=100.0 * (q.video_score >= t1)).groupby("attack_type")[["o", "m"]].mean())
print(pd.concat(g).groupby(level=0).mean().round(1).to_string())
