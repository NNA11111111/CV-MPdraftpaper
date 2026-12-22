# -*- coding: utf-8 -*-
"""Trích đặc trưng CASIA cho 17 mạng, so điểm video với file nhóm đã lưu. Chạy: python trich_casia_17.py <thư mục f_*.csv>"""
import glob, json, os, sys, time
import cv2, numpy as np, pandas as pd, torch
from mang import ANH, LUOT, cat_mat, dac_trung, nap
torch.set_num_threads(6)
TEN = {"CE": "CE_CLEAN", "CleanAux": "C_FULL_crop15", "WBST": "P3_SF", "NoGate": "NOGATE", "MAST": "R7_SC_FULL"}
X, meta = {}, {}
for tap in ("train", "test"):
    d = pd.read_csv(f"{sys.argv[1]}/f_MAST_s100_{tap}.csv").dropna(subset=["pad_score", "bbox_xyxy"]).reset_index(drop=True)
    X[tap] = np.stack([cat_mat(cv2.imdecode(np.fromfile(os.path.join(ANH, p.split("/casiafasd/")[1]), np.uint8), 1), json.loads(b)).transpose(2, 0, 1) for p, b in zip(d.image_path, d.bbox_xyxy)])
    meta[tap] = d
o = {f"{t}_{c}": v for t, d in meta.items() for c, v in (("y", d.binary_label.to_numpy()), ("vid", d.video_id.to_numpy().astype(str)), ("sub", d.subject_id.to_numpy()))}
for n, s in LUOT:
    t0 = time.time(); net = nap(f"{n}_s{s}"); r = []
    for tap in ("train", "test"):
        e, z = dac_trung(net, X[tap]); o[f"{n}_{s}_{tap}_e"], o[f"{n}_{s}_{tap}_z"] = e, z
        c = [f for f in glob.glob(f"artifact_goc/*{TEN[n]}*__{tap}__video_predictions.csv") if (f"crop15_s{s}" in f) or (f"s{s}__" in f and "crop15_s" not in f)]
        g = pd.read_csv(c[0]).set_index("video_id").video_score; k = meta[tap].assign(z=z).groupby("video_id").z.mean()
        j = k.index.intersection(g.dropna().index); r.append(f"{tap}: lệch lớn nhất {np.abs(k[j]-g[j]).max():.3f} trên {len(j)} video")
    print(n, s, " | ".join(r), f"| {time.time()-t0:.0f}s", flush=True)
np.savez_compressed("dac_trung_casia_17.npz", **o)
print("XONG")
