# -*- coding: utf-8 -*-
"""Thăm dò: gộp điểm của nhiều seed (ensemble) có hơn đổi cách huấn luyện không? Chỉ dùng dự đoán đã lưu."""
import contextlib, io, sys, itertools
import numpy as np
with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
    from hieu_chinh_nguong import C, L, loi
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8")
K = sorted({k[:2] for k in C})
def bang(t, k, phan):
    if t == "CASIA":
        d = C[k + ("train" if phan == "chinh" else "test",)].sort_values("video_id").set_index("video_id")
        return d.video_score, 1 - d.binary_label
    d = L[k + ("dev" if phan == "chinh" else "eval",)].sort_values("path").set_index("path")
    return d.pad_logit_score, (d.label == 0).astype(int)
S = {}
for t in ("CASIA", "LCC"):
    for p in ("chinh", "cham"):
        cot = [bang(t, k, p) for k in K]
        assert all(c[0].index.equals(cot[0][0].index) for c in cot)
        S[t, p] = (np.stack([c[0].to_numpy() for c in cot], 1), cot[0][1].to_numpy())
def do(t, nhom):
    a, ya = S[t, "chinh"]; b, yb = S[t, "cham"]
    i = [K.index(k) for k in nhom]; xa, xb = a[:, i].mean(1), b[:, i].mean(1)
    return (100 * roc_auc_score(yb, xb),) + loi(yb, xb, np.percentile(xa[ya == 1], 20))
for t in ("CASIA", "LCC"):
    don = np.array([do(t, [k]) for k in K])
    print(f"\n{t}: từng mô hình đơn: AUC {don[:,0].mean():.2f} (min {don[:,0].min():.2f}, max {don[:,0].max():.2f}) ACER {don[:,3].mean():.2f}")
    for v in sorted({k[0] for k in K}):
        n = [k for k in K if k[0] == v and k[1] != 105][:3]
        g, m = do(t, n), np.mean([do(t, [k]) for k in n], 0)
        print(f"  gộp {len(n)} seed của {v:11}: AUC {m[0]:.2f} -> {g[0]:.2f} | ACER {m[3]:.2f} -> {g[3]:.2f}")
    for n in (2, 3, 5):
        rng = np.random.default_rng(0)
        r = np.array([do(t, [K[j] for j in rng.choice(len(K), n, replace=False)]) for _ in range(150)])
        print(f"  gộp {n} mô hình bất kỳ: AUC {r[:,0].mean():.2f} ± {r[:,0].std():.2f} | ACER {r[:,3].mean():.2f} ± {r[:,3].std():.2f}")
    g = do(t, K); print(f"  gộp cả 17: AUC {g[0]:.2f} | APCER {g[1]:.1f} BPCER {g[2]:.1f} ACER {g[3]:.2f}")
