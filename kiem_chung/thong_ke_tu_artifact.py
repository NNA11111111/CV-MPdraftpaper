# -*- coding: utf-8 -*-
"""Tính lại thống kê MAST-PAD từ artifact gốc của nhóm (repo face-auth, commit b9f3dc6a5d).

Chạy:  python thong_ke_tu_artifact.py artifact_goc
Số 'theo bài' của seed 42 là SUY RA từ mean/SD trong bài, vì repo không có artifact seed 42.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifact_goc")
TEN = {"CE_CLEAN": "CE-only", "C_FULL": "Clean+Aux", "P3_SF": "WBST (σ=1/18)",
       "R7_SC_NOGATE": "MAST w/o Gate", "R7_SC_FULL": "MAST-PAD"}


def nhan_dien(f):
    b = os.path.basename(f)
    v = next(k for k in ("CE_CLEAN", "R7_SC_NOGATE", "R7_SC_FULL", "P3_SF", "C_FULL") if k in b)
    tail = b.split("crop15", 1)[1]
    s = next((x for x in ("101", "102", "105") if "crop15_s" + x in b), None)
    if s is None:
        s = next(x for x in ("100", "101", "102", "105") if "s" + x + "__" in b)
    return TEN[v], int(s), tail


lcc, casia, src, hist, diag = {}, {}, {}, {}, {}
for f in glob.glob(D + "/*"):
    try:
        v, s, _ = nhan_dien(f)
    except StopIteration:
        continue
    if f.endswith("lcc_combined_metrics.json"):
        lcc[v, s] = json.load(open(f))
    elif f.endswith("test_metrics.json"):
        src[v, s] = json.load(open(f))
    elif f.endswith("combined__video_predictions.csv"):
        casia[v, s] = pd.read_csv(f)
    elif f.endswith("training_history.csv"):
        hist[v, s] = pd.read_csv(f)
    elif f.endswith("spectral_diagnostics.csv"):
        diag[v, s] = pd.read_csv(f)

ex = next(iter(casia.values()))
print("Cột CASIA:", list(ex.columns))
lab = next(c for c in ("label", "binary_label", "y", "real_label") if c in ex.columns)
sc = next(c for c in ex.columns if "score" in c and "calib" not in c)
vid = next(c for c in ex.columns if "video_id" in c or c == "video")


def chuan(d):
    ok = d[sc].notna()
    for c in ("eligible", "valid_video", "usable", "is_valid", "scored", "scorable"):
        if c in d.columns:
            ok &= d[c].astype(bool)
    for c in ("valid_frames", "n_valid_frames", "valid_frame_count", "num_valid_frames"):
        if c in d.columns:
            ok &= d[c] >= 4
    return d[ok].set_index(vid).sort_index()


print("\n=== 1. AUC từng seed từ artifact (LCC gộp ảnh | CASIA video) ===")
A = {}
for k in sorted(set(lcc) | set(casia)):
    a = 100 * lcc[k]["auc"] if k in lcc else np.nan
    c = np.nan
    if k in casia:
        d = chuan(casia[k])
        c = 100 * roc_auc_score((d[lab] == 0).astype(int), d[sc])
    A[k] = (a, c)
    m, q = src.get(k, {}), lcc.get(k, {})
    print(f"{k[0]:15} s{k[1]} | LCC {a:7.3f} | CASIA {c:7.3f} | ACER nguồn {100*m.get('acer',np.nan):.3f} | "
          f"LCC APCER {100*q.get('apcer',np.nan):5.2f} BPCER {100*q.get('bpcer',np.nan):5.2f} ACER {100*q.get('acer',np.nan):5.2f}")

BAI = {"CE-only": ((84.30, .84), (88.90, 1.23)), "Clean+Aux": ((85.24, .58), (91.33, .70)),
       "MAST w/o Gate": ((85.90, 1.02), (91.52, 1.15)), "MAST-PAD": ((85.99, .22), (92.24, 1.40))}
print("\n=== 2. Bài ghi seed 42/100/101. Seed 42 suy ra = 3*mean - s100 - s101; kiểm bằng SD ===")
S42 = {}
for v, (l, c) in BAI.items():
    r = []
    for j, (m, sd) in enumerate((l, c)):
        a, b = A[v, 100][j], A[v, 101][j]
        x = 3 * m - a - b
        r.append(x)
        print(f"{v:15} {'LCC  ' if j == 0 else 'CASIA'}: s100={a:.2f} s101={b:.2f} -> s42={x:.2f} | SD tính lại {np.std([a, b, x], ddof=1):.2f} so với bài {sd:.2f}")
    S42[v] = r


def cap(v1, v2, seeds, j):
    g = lambda v, s: S42[v][j] if s == 42 else A[v, s][j]
    d = np.array([g(v1, s) - g(v2, s) for s in seeds])
    n = len(d)
    t, p = stats.ttest_1samp(d, 0)
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n**.5
    return f"{d.mean():+.2f} ± {d.std(ddof=1):.2f} | KTC95 [{d.mean()-h:+.2f}; {d.mean()+h:+.2f}] | p={p:.3f} | từng seed {np.round(d, 2).tolist()}"


print("\n=== 3. Chênh lệch ghép cặp theo từng bộ seed ===")
for v1, v2, bo in (("MAST-PAD", "Clean+Aux", [(42, 100, 101), (100, 101, 102), (42, 100, 101, 102)]),
                   ("MAST-PAD", "MAST w/o Gate", [(42, 100, 101), (100, 101, 105), (42, 100, 101, 105)]),
                   ("MAST-PAD", "WBST (σ=1/18)", [(100, 101, 102)]),
                   ("WBST (σ=1/18)", "Clean+Aux", [(100, 101, 102)]),
                   ("Clean+Aux", "CE-only", [(42, 100, 101), (100, 101, 102), (42, 100, 101, 102)])):
    for s in bo:
        for j, t in enumerate(("LCC  ", "CASIA")):
            if any(x != 42 and ((v1, x) not in A or (v2, x) not in A or np.isnan(A[v1, x][j]) or np.isnan(A[v2, x][j])) for x in s):
                print(f"{v1} - {v2} {s} {t}: thiếu artifact")
                continue
            print(f"{v1} - {v2} {s} {t}: {cap(v1, v2, s, j)}")

print("\n=== 4. Trung bình theo bộ seed có artifact ===")
for v in TEN.values():
    ss = sorted(s for (w, s) in A if w == v)
    for bo in ([[100, 101, 102]] if ss == [100, 101, 102] else [[100, 101, 102], ss]):
        if set(bo) <= set(ss):
            for j, t in enumerate(("LCC  ", "CASIA")):
                x = np.array([A[v, s][j] for s in bo])
                x = x[~np.isnan(x)]
                print(f"{v:15} {t} seed {bo}: {x.mean():.2f} ± {x.std(ddof=1):.2f} (n={len(x)})")

print("\n=== 5. Bootstrap hai tầng (seed x chủ thể) MAST-PAD - Clean+Aux trên CASIA, seed 100/101/102 ===")
ds = [(chuan(casia["MAST-PAD", s]), chuan(casia["Clean+Aux", s])) for s in (100, 101, 102)]
idx = ds[0][0].index
assert all(a.index.equals(idx) and b.index.equals(idx) for a, b in ds)
y = (ds[0][0][lab] == 0).to_numpy().astype(int)
sub = ds[0][0]["subject_id"].astype(str).to_numpy() if "subject_id" in ds[0][0].columns else np.array([str(i).split("_")[0] for i in idx])
print("video:", len(y), "| chủ thể:", len(set(sub)))
P = [(a[sc].to_numpy(), b[sc].to_numpy()) for a, b in ds]
K = sorted(set(sub))
Z = np.array([[u == k for u in sub] for k in K], float)          # chủ thể x video
n1, n0 = Z @ y, Z @ (1 - y)


def khoi(ss):
    """Gộp ma trận so sánh từng cặp (thật, giả) theo chủ thể, để bootstrap chỉ còn phép nhân 30x30."""
    M = (ss[:, None] > ss[None, :]) + 0.5 * (ss[:, None] == ss[None, :])
    return (Z * y) @ M @ (Z * (1 - y)).T


B = [(khoi(a), khoi(b)) for a, b in P]
one = np.ones(len(K))
assert all(abs(one @ Ba @ one / (n1.sum() * n0.sum()) - roc_auc_score(y, a)) < 1e-12 for (Ba, _), (a, _) in zip(B, P))
rng = np.random.default_rng(0)
C = rng.multinomial(len(K), one / len(K), 10000).astype(float)   # số lần mỗi chủ thể được chọn
den = (C @ n1) * (C @ n0)
dd = np.stack([(((C @ Ba) * C).sum(1) - ((C @ Bb) * C).sum(1)) / den for Ba, Bb in B], 1) * 100
out = {"chỉ chủ thể (cách của bài)": dd.mean(1),
       "seed x chủ thể": np.take_along_axis(dd, rng.integers(0, 3, (10000, 3)), 1).mean(1)}
for k, x in out.items():
    print(f"  {k}: KTC95 [{np.percentile(x, 2.5):+.2f}; {np.percentile(x, 97.5):+.2f}]")

print("\n=== 6. Tỷ lệ mở gate, lật nhãn theo seed (epoch cuối có ghi) ===")
for k, d in sorted(diag.items()):
    c = [x for x in ("harmful_fraction", "spectral_flip_rate", "margin_drop") if x in d.columns]
    e = d.iloc[-1]
    print(f"{k[0]:15} s{k[1]} epoch {int(e['epoch'])}: " + ", ".join(f"{x}={e[x]:.4f}" for x in c)
          + (f" | khoảng gate {d['harmful_fraction'].min():.3f}-{d['harmful_fraction'].max():.3f}" if "harmful_fraction" in d else ""))

print("\n=== 7. Lịch sử huấn luyện ===")
for k, d in sorted(hist.items()):
    t = [c for c in d.columns if "sec" in c or "time" in c or "elapsed" in c]
    print(f"{k[0]:15} s{k[1]}: {len(d)} epoch | cột thời gian {t} " + (f"| tổng {d[t[0]].sum()/3600:.2f} giờ" if t else ""))
