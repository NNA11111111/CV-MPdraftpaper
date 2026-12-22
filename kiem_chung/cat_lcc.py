# -*- coding: utf-8 -*-
"""Cắt mặt LCC-FASD theo khung mặt nhóm đã lưu -> lcc_crop.npz (development + evaluation)."""
import glob, json, os, re, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from mang import G, cat_mat
cv2.setNumThreads(1)
goc = os.path.join(G, "du_lieu", "lcc_zip", "lcc-fasd.zip")
z0 = zipfile.ZipFile(goc)
ten = {n.replace("\\", "/"): n for n in z0.namelist()}
tim = {}
for n in ten:
    m = re.search(r"LCC_FASD_(development|evaluation)/(real|spoof)/[^/]+$", n)
    if m:
        tim[m.group(0)] = ten[n]
print("ảnh dev+eval trong zip:", len(tim), flush=True)
import threading
loc = threading.local()
def doc(a):
    khoa, box = a
    if not hasattr(loc, "z"):
        loc.z = zipfile.ZipFile(goc)
    im = cv2.imdecode(np.frombuffer(loc.z.read(tim[khoa]), np.uint8), cv2.IMREAD_COLOR)
    return cat_mat(im, box).transpose(2, 0, 1)
o = {}
for tap, f, pre in (("dev", "lcc_development_bbox_cache", ""), ("eval", "lcc_official_evaluation_bbox_cache", "LCC_FASD_evaluation/")):
    r = json.load(open(os.path.join(G, "du_lieu", "lcc_bbox", f + ".dl"), encoding="utf-8"))["records"]
    k = [a for a in sorted(r) if r[a]["usable_for_pad"]]
    thieu = [a for a in k if pre + a not in tim]
    assert not thieu, (tap, len(thieu), thieu[:3])
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(doc, [(pre + a, r[a]["bbox_xyxy"]) for a in k], chunksize=32)))
    o[tap + "_X"], o[tap + "_path"] = X, np.array(k)
    print(tap, X.shape, flush=True)
np.savez(os.path.join(G, "du_lieu", "lcc_crop.npz"), **o)
print("XONG")
