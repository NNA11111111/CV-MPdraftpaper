# -*- coding: utf-8 -*-
"""Gộp 3 phần đặc trưng LCC, gắn nhãn và mã người -> dac_trung_lcc_17.npz"""
import os, re, sys
import numpy as np
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
D = np.load("../du_lieu/lcc_crop.npz"); o = {}
for i in range(3): o.update(np.load(f"_lcc_phan_{i}.npz"))
for t in ("dev", "eval"):
    p = D[t + "_path"]; o[t + "_y"] = np.array([0 if "real/" in a else 1 for a in p])
o["dev_sub"] = np.array([re.search(r"id(\d+)", a).group(1) for a in D["dev_path"]])
np.savez("dac_trung_lcc_17.npz", **o)
print(len([k for k in o if k.endswith("eval_e")]), "mạng | dev", Counter(o["dev_y"].tolist()), "| eval", Counter(o["eval_y"].tolist()))
