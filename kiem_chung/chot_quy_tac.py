# -*- coding: utf-8 -*-
"""Số liệu nền để chốt quy tắc: mức q chọn chéo giữa hai bộ, đường cong số người chỉ dùng ảnh thật.
Chạy: python chot_quy_tac.py"""
import contextlib, io, os, re, sys
import numpy as np
with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
    import hieu_chinh_nguong as h
from hieu_chinh_nguong import C, L, loi
sys.stdout.reconfigure(encoding="utf-8")


def lay(ten, k):
    if ten == "CASIA":
        a, b = C[k + ("train",)], C[k + ("test",)]
        r = a[a.binary_label == 0]
        return r.video_score.to_numpy(), r.subject_id.to_numpy(), 1 - b.binary_label.to_numpy(), b.video_score.to_numpy()
    a, b = L[k + ("dev",)], L[k + ("eval",)]
    r = a[a.label == 0]
    return r.pad_logit_score.to_numpy(), r.path.str.extract(r"id(\d+)")[0].to_numpy(), (b.label == 0).astype(int).to_numpy(), b.pad_logit_score.to_numpy()


Q = (5, 10, 15, 20, 25, 30, 35, 40)
K = sorted({k[:2] for k in C})
E = {}
for t in ("CASIA", "LCC"):
    M = np.array([[loi(yb, xb, np.percentile(r, q)) for q in Q] for r, _, yb, xb in (lay(t, k) for k in K)])
    E[t] = M
    r, u, _, _ = lay(t, K[0])
    print(f"{t}: {len(r)} mẫu thật để chỉnh, của {len(set(u))} người")
    for i, q in enumerate(Q):
        print(f"   q={q:2d}%: APCER {M[:, i, 0].mean():5.1f} BPCER {M[:, i, 1].mean():5.1f} ACER {M[:, i, 2].mean():5.2f}")
for a, b in (("LCC", "CASIA"), ("CASIA", "LCC")):
    i = int(E[a][:, :, 2].mean(0).argmin())
    print(f"Chọn q trên {a} -> q={Q[i]}%, áp cho {b}: APCER {E[b][:, i, 0].mean():.1f} BPCER {E[b][:, i, 1].mean():.1f} ACER {E[b][:, i, 2].mean():.2f}")
rng = np.random.default_rng(0)
for t, ns in (("CASIA", (1, 2, 3, 5, 10, 20)), ("LCC", (1, 2, 3, 5, 10, 20))):
    for n in ns:
        e = []
        for k in K:
            r, u, yb, xb = lay(t, k)
            p = np.unique(u)
            for _ in range(100):
                e.append(loi(yb, xb, np.percentile(r[np.isin(u, rng.choice(p, min(n, len(p)), replace=False))], 20)))
        e = np.array(e)
        print(f"{t}, chỉ ảnh thật, q=20%, {n:2d} người: ACER {e[:, 2].mean():.2f} (5%-95% {np.percentile(e[:, 2], 5):.1f}-{np.percentile(e[:, 2], 95):.1f}) APCER {e[:, 0].mean():.1f}")
