# -*- coding: utf-8 -*-
"""Kiểm chứng 'học lại lớp cuối' trên 17 lượt x 2 bộ, theo giao_thuc_kiem_chung.json (đã khóa trước).

Chạy:  python kiem_chung_lop_cuoi.py casia|lcc
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
GT = json.load(open("giao_thuc_kiem_chung.json", encoding="utf-8"))
BO = sys.argv[1]
Z = dict(np.load(f"dac_trung_{BO}_17.npz"))
LUOT = [("CE", s) for s in (100, 101, 102, 105)] + [("CleanAux", s) for s in (100, 101, 102)] + [("WBST", s) for s in (100, 101, 102)] \
    + [("NoGate", s) for s in (100, 101, 105)] + [("MAST", s) for s in (100, 101, 102, 105)]
A, B = ("train", "test") if BO == "casia" else ("dev", "eval")
ya, sa, yb = Z[A + "_y"], Z[A + "_sub"], Z[B + "_y"]          # y = 1 là giả mạo


class Gom:
    """Gộp điểm khung thành điểm video (CASIA) hoặc giữ nguyên theo ảnh (LCC)."""

    def __init__(s, vid, y):
        if vid is None:
            s.k, s.y = None, y
            return
        u, s.i, s.n = np.unique(vid, return_inverse=True, return_counts=True)
        s.k = s.n >= 4
        s.y = np.array([y[vid == a][0] for a in u])[s.k]

    def __call__(s, x):
        return x if s.k is None else (np.bincount(s.i, x) / s.n)[s.k]


gb = Gom(Z[B + "_vid"] if BO == "casia" else None, yb)
NGUOI = np.array([p for p in np.unique(sa) if (ya[sa == p] == 0).any() and (ya[sa == p] == 1).any()])


def do(x, t):
    v, y = gb(x), gb.y
    r = y == 0
    auc = (rankdata(v)[r].sum() - r.sum() * (r.sum() + 1) / 2) / (r.sum() * (~r).sum())
    a, b = 100 * (v[~r] >= t).mean(), 100 * (v[r] < t).mean()
    return 100 * auc, a, b, (a + b) / 2


def hoc(E, m, C=.01):
    mu, sd = E[m].mean(0), E[m].std(0) + 1e-6
    l = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit((E[m] - mu) / sd, (ya[m] == 0).astype(int))
    return lambda X: l.decision_function((X - mu) / sd)


def moc(z, m):
    """Mốc chỉnh ngưỡng; CASIA tính cả mức video lẫn mức khung, trả về cả hai."""
    r = m & (ya == 0)
    t = [np.percentile(z[r], 20)]
    if BO == "casia":
        v = Z[A + "_vid"][r]
        t.append(np.percentile([z[r][v == a].mean() for a in np.unique(v)], 20))
    return t


def chay(n, lan):
    rng = np.random.default_rng(0)
    bo_nguoi = [rng.choice(NGUOI, n, replace=False) for _ in range(lan)]
    K = {}
    for luot in LUOT:
        Ea, Eb = Z[f"{luot[0]}_{luot[1]}_{A}_e"], Z[f"{luot[0]}_{luot[1]}_{B}_e"]
        za, zb = Z[f"{luot[0]}_{luot[1]}_{A}_z"], Z[f"{luot[0]}_{luot[1]}_{B}_z"]
        P, Q = [], []
        for c in bo_nguoi:
            m = np.isin(sa, c)
            P.append([do(zb, t) for t in moc(za, m)])
            Q.append(do(hoc(Ea, m)(Eb), 0))
        P = np.array(P).mean(0)
        K[luot] = P[P[:, 3].argmin()], np.array(Q)              # lấy mốc MẠNH hơn cho công bằng
    return K


print(f"{BO.upper()}: {len(NGUOI)} người có cả ảnh thật và giả trong tập chỉnh | mẫu chấm {len(gb.y)} ({(gb.y == 0).sum()} thật)")
K = chay(GT["so_nguoi"], GT["so_lan_chon_ngau_nhien"])
print(f"\n=== KIỂM CHÍNH: {GT['so_nguoi']} người ===\n{'lượt':14}| mốc chỉnh ngưỡng: AUC  APCER BPCER ACER | học lại lớp cuối: AUC  APCER BPCER ACER (tệ nhất) | giảm")
G = {}
for l, (p, q) in K.items():
    m = q.mean(0)
    G[l] = p[3] - m[3]
    print(f"{l[0]:9}{l[1]:4} | {p[0]:17.1f} {p[1]:6.1f} {p[2]:5.1f} {p[3]:5.1f} | {m[0]:17.1f} {m[1]:6.1f} {m[2]:5.1f} {m[3]:5.1f} ({q[:, 3].max():.1f}) | {G[l]:+.1f}")
g = np.array(list(G.values()))
dat = int((g >= 5).sum())
print(f"\nGiảm trung bình {g.mean():.2f} ± {g.std(ddof=1):.2f} điểm; số lượt giảm >= 5 điểm: {dat}/17; số lượt có giảm: {(g > 0).sum()}/17")
print("TIÊU CHÍ (>=14/17 lượt giảm >=5 điểm):", "ĐẠT" if dat >= 14 else "KHÔNG ĐẠT")
print("\nTheo cách huấn luyện (trung bình các seed):")
for v in ("CE", "CleanAux", "WBST", "NoGate", "MAST"):
    k = [l for l in LUOT if l[0] == v]
    er = []
    for l in k:
        lam = np.linalg.eigvalsh(np.cov(Z[f"{l[0]}_{l[1]}_{B}_e"].T))
        er.append(lam.sum() ** 2 / (lam ** 2).sum())
    print(f"  {v:9} mốc {np.mean([K[l][0][3] for l in k]):5.1f} -> {np.mean([K[l][1][:, 3].mean() for l in k]):5.1f} | AUC {np.mean([K[l][0][0] for l in k]):.1f} -> {np.mean([K[l][1][:, 0].mean() for l in k]):.1f} | số chiều hiệu dụng {np.mean(er):.2f} ({min(er):.2f}-{max(er):.2f})")
print("\nPhụ: theo số người (trung bình 17 lượt)")
for n in [x for x in (1, 2, 3, 5, 9, 10, 20) if x <= len(NGUOI)]:
    k = chay(n, 1 if n == len(NGUOI) else 8)
    print(f"  {n:2d} người: mốc {np.mean([v[0][3] for v in k.values()]):5.1f} | học lại {np.mean([v[1][:, 3].mean() for v in k.values()]):5.1f} | AUC {np.mean([v[1][:, 0].mean() for v in k.values()]):.1f}", flush=True)
