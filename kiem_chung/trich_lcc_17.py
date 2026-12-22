# -*- coding: utf-8 -*-
"""Trích đặc trưng LCC cho 17 mạng, so từng ảnh với điểm nhóm đã lưu. Chạy: python trich_lcc_17.py <phần i> <tổng n>"""
import glob, os, re, sys, time
import numpy as np, pandas as pd, torch
from mang import G, LUOT, dac_trung, nap
i, n = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(4)
TEN = {"CE": "CE_CLEAN_FULL", "CleanAux": "__C_FULL", "WBST": "P3_SF", "NoGate": "NOGATE", "MAST": "R7_SC_FULL"}
D = np.load(os.path.join(G, "du_lieu", "lcc_crop.npz"))
X = {t: D[t + "_X"] for t in ("dev", "eval")}; P = {t: D[t + "_path"] for t in X}
o = {}
for a, s in LUOT[i::n]:
    t0 = time.time(); net = nap(f"{a}_s{s}"); r = []
    for tap, dai in (("dev", "development"), ("eval", "evaluation")):
        e, z = dac_trung(net, X[tap]); o[f"{a}_{s}_{tap}_e"], o[f"{a}_{s}_{tap}_z"] = e, z
        c = sorted(f for f in glob.glob(f"du_doan_lcc/*__s{s}__*{dai}_predictions.csv") if TEN[a] in f)
        g = pd.read_csv(c[0]).set_index("path").pad_logit_score.reindex(P[tap])
        d = np.abs(z - g.to_numpy()); r.append(f"{tap}: lệch TB {np.nanmean(d):.4f}, lớn nhất {np.nanmax(d):.3f}, tương quan {np.corrcoef(z[~np.isnan(d)], g[~np.isnan(d)])[0,1]:.6f}, thiếu {np.isnan(d).sum()}")
    print(a, s, " | ".join(r), f"| {time.time()-t0:.0f}s", flush=True)
np.savez(f"_lcc_phan_{i}.npz", **o)
print("XONG phần", i)
