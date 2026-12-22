# -*- coding: utf-8 -*-
"""Phép kiểm phụ cho 'học lại lớp cuối' (viết trước khi có kết quả 17 lượt). Chạy: python kiem_chung_phu.py casia|lcc
 1. Mốc công bằng: cũng được dùng ảnh thật + giả của 5 người, nhưng chỉ chỉnh ngưỡng trên điểm có sẵn.
 2. C chọn bằng bỏ-từng-người trong đúng 5 người đó (không nhìn tập chấm).
 3. Đối chứng xáo nhãn."""
import contextlib, io, sys
import numpy as np
with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
    import kiem_chung_lop_cuoi as K
import warnings; warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
Z, ya, sa, A, B = K.Z, K.ya, K.sa, K.A, K.B
def nguong_hai_lop(z, y):
    t = np.unique(z)
    ap = np.array([(z[y == 1] >= a).mean() for a in t]); bp = np.array([(z[y == 0] < a).mean() for a in t])
    return t[(ap + bp).argmin()]
def acer0(s, y): return ((s[y == 1] >= 0).mean() + (s[y == 0] < 0).mean()) / 2
CS = (1e-3, 1e-2, 1e-1, 1.0)
R = {}
for v, s in K.LUOT:
    Ea, Eb = Z[f"{v}_{s}_{A}_e"], Z[f"{v}_{s}_{B}_e"]; za, zb = Z[f"{v}_{s}_{A}_z"], Z[f"{v}_{s}_{B}_z"]
    rng = np.random.default_rng(0); r = []
    for j in range(5):
        c = rng.choice(K.NGUOI, 5, replace=False); m = np.isin(sa, c)
        a = K.do(zb, nguong_hai_lop(za[m], ya[m]))[3]
        b = K.do(K.hoc(Ea, m)(Eb), 0)[3]
        e = [np.mean([acer0(K.hoc(Ea, m & (sa != p), C)(Ea[m & (sa == p)]), ya[m & (sa == p)]) for p in c]) for C in CS]
        d = K.do(K.hoc(Ea, m, CS[int(np.argmin(e))])(Eb), 0)[3]
        y0 = K.ya.copy(); i = np.flatnonzero(m); K.ya[i] = rng.permutation(K.ya[i]); x = K.do(K.hoc(Ea, m)(Eb), 0)[3]; K.ya[:] = y0
        r.append((a, b, d, x))
    R[v, s] = np.mean(r, 0)
    print(f"{v:9}{s} | ngưỡng có dùng ảnh giả {R[v,s][0]:5.1f} | học lại C=0,01 {R[v,s][1]:5.1f} | học lại, C tự chọn {R[v,s][2]:5.1f} | xáo nhãn {R[v,s][3]:5.1f}", flush=True)
q = np.array(list(R.values()))
print("Trung bình 17 lượt:", np.round(q.mean(0), 1), "| học lại thắng mốc công bằng:", int((q[:, 1] < q[:, 0]).sum()), "/17, thắng >=5 điểm:", int((q[:, 0] - q[:, 1] >= 5).sum()), "/17")
