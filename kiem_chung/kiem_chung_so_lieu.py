# -*- coding: utf-8 -*-
"""Kiểm chứng các con số công bố trong bản nháp MAST-PAD.

Chỉ dùng số đã in trong bài báo / báo cáo / thư phản hồi, KHÔNG cần dữ liệu hay checkpoint.
Chạy:  python kiem_chung_so_lieu.py
"""
import sys
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")


def tieu_de(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ---------------------------------------------------------------- 1. Tham số, MACs
tieu_de("1. THAM SỐ VÀ MACs CỦA MiniFASNetV2 (đầu vào 80x80, 2 lớp)")
KEEP = [32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 231, 231, 128,
        231, 231, 128, 52, 52, 128, 26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26, 128,
        308, 308, 128, 26, 26, 128, 26, 26, 128, 512, 512]


def dem(num_classes=2, head_bias=False, size=80):
    p = m = 0
    s = size

    def conv(ci, co, k, st, pad, g=1, prelu=True):
        nonlocal p, m, s
        s = (s + 2 * pad - k) // st + 1
        w = ci // g * co * k * k
        p += w + 2 * co + (co if prelu else 0)      # conv + BN(gamma,beta) + PReLU
        m += w * s * s

    def dw(ci, c1, c2, co, st):
        conv(ci, c1, 1, 1, 0)
        conv(c1, c2, 3, st, 1, g=c1)
        conv(c2, co, 1, 1, 0, prelu=False)

    k = KEEP
    conv(3, k[0], 3, 2, 1)
    conv(k[0], k[1], 3, 1, 1, g=k[1])
    dw(k[1], k[2], k[3], k[4], 2)
    for i in range(4):
        dw(*k[4 + 3 * i:8 + 3 * i], 1)
    dw(*k[16:20], 2)
    for i in range(6):
        dw(*k[19 + 3 * i:23 + 3 * i], 1)
    dw(*k[37:41], 2)
    for i in range(2):
        dw(*k[40 + 3 * i:44 + 3 * i], 1)
    conv(k[46], k[47], 1, 1, 0)
    conv(k[47], k[48], s, 1, 0, g=k[48], prelu=False)
    p += 512 * 128 + 2 * 128 + 128 * num_classes + (num_classes if head_bias else 0)
    m += 512 * 128 + 128 * num_classes
    return p, m


for hb in (False, True):
    p, m = dem(head_bias=hb)
    print(f"đầu PAD bias={hb!s:5}: {p:,} tham số | {m:,} MACs | {2*m/1e9:.5f} GFLOPs")
print("Bài báo ghi:      434,434 tham số | 40,810,892 MACs | 0.08162 GFLOPs")
print(f"Ba đầu phụ (11+5+40 đầu ra, có bias): {128*56+56:,}  | báo cáo: 441,658-434,434 = {441658-434434:,}")

# ---------------------------------------------------------------- 2. Kiểm định theo seed
tieu_de("2. KIỂM ĐỊNH T GHÉP CẶP THEO SEED (n = 3, từ mean ± SD đã công bố)")
CAP = {
    "Clean+Aux - CE-only   | LCC  ": (0.95, 0.93),
    "Clean+Aux - CE-only   | CASIA": (2.43, 0.62),
    "MAST - Clean+Aux      | LCC  ": (0.75, 0.70),
    "MAST - Clean+Aux      | CASIA": (0.91, 0.71),
    "MAST - MAST w/o Gate  | LCC  ": (0.09, 1.05),
    "MAST - MAST w/o Gate  | CASIA": (0.72, 2.08),
}


def so_seed(d, alpha=0.05, power=0.8):
    n = 2
    while n < 200000:
        tc = stats.t.ppf(1 - alpha / 2, n - 1)
        nc = d * np.sqrt(n)
        if stats.nct.sf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc) >= power:
            return n
        n += 1
    return n


print(f"{'So sánh':32}{'t':>7}{'p 2 phía':>10}{'KTC 95% theo seed':>22}{'seed cần (80%)':>16}")
for k, (mu, sd) in CAP.items():
    se = sd / np.sqrt(3)
    t = mu / se
    p = 2 * stats.t.sf(abs(t), 2)
    h = stats.t.ppf(.975, 2) * se
    print(f"{k:32}{t:7.2f}{p:10.3f}{f'[{mu-h:+.2f}; {mu+h:+.2f}]':>22}{so_seed(mu/sd):16d}")
print("Lưu ý: 'seed cần' giả định kích thước hiệu ứng quan sát được là đúng; với n=3 ước lượng này rất thô.")
for n in (5, 10):
    tc = stats.t.ppf(.975, n - 1)
    d = next(x for x in np.arange(.1, 6, .005)
             if stats.nct.sf(tc, n - 1, x * np.sqrt(n)) >= .8)
    print(f"n={n:2d} seed: phát hiện được (80% lực) hiệu ứng >= {d:.2f} x SD, tức >= {d*.70:.2f} pp nếu SD=0.70")

# ---------------------------------------------------------------- 3. Tính nhất quán nội bộ
tieu_de("3. TÍNH NHẤT QUÁN: tương quan seed suy ra từ SD, và giá trị từng seed của MAST-PAD")
SD = {"CE": (.84, 1.23), "Aux": (.58, .70), "NoGate": (1.02, 1.15), "MAST": (.22, 1.40)}
for a, b, d in [("Aux", "CE", (.93, .62)), ("MAST", "Aux", (.70, .71)), ("MAST", "NoGate", (1.05, 2.08))]:
    for j, ten in enumerate(("LCC", "CASIA")):
        r = (SD[a][j]**2 + SD[b][j]**2 - d[j]**2) / (2 * SD[a][j] * SD[b][j])
        print(f"  corr({a},{b}) {ten:5}: {r:+.2f} {'(hợp lệ)' if abs(r) <= 1.02 else '(VÔ LÝ)'}")
for ten, mean, sd, s42 in (("LCC", 85.99, .22, 85.76), ("CASIA", 92.24, 1.40, 92.45)):
    d1 = s42 - mean
    S, Q = -d1, 2 * sd**2 - d1**2
    disc = max(2 * Q - S**2, 0)
    a, b = (S + disc**.5) / 2, (S - disc**.5) / 2
    print(f"  {ten:5}: seed 42 = {s42}; hai seed còn lại suy ra ~ {mean+a:.2f} và {mean+b:.2f}")

# ---------------------------------------------------------------- 4. Điểm vận hành
tieu_de("4. ĐIỂM VẬN HÀNH TẠI NGƯỠNG NGUỒN (có trong báo cáo, KHÔNG có trong bài báo)")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z*z/(2*n)) / (1 + z*z/n)
    h = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return 100*(c-h), 100*(c+h)


for ten, ap, na, bp, nr in (("LCC", 9.8558, 16853, 41.7311, 1941), ("CASIA", 1.4925, 268, 48.8889, 90)):
    fa, fr = round(ap*na/100), round(bp*nr/100)
    print(f"  {ten:5}: FA={fa}/{na} -> APCER {100*fa/na:.4f}%  | FR={fr}/{nr} -> BPCER {100*fr/nr:.4f}% "
          f"KTC95 [{wilson(fr,nr)[0]:.1f}; {wilson(fr,nr)[1]:.1f}] | ACER {(100*fa/na+100*fr/nr)/2:.2f}%")


def hanley(a, npos, nneg):
    q1, q2 = a/(2-a), 2*a*a/(1+a)
    return 100*np.sqrt((a*(1-a)+(npos-1)*(q1-a*a)+(nneg-1)*(q2-a*a))/(npos*nneg))


for ten, a, npos, nneg in (("LCC", .8599, 1941, 16853), ("CASIA", .9224, 90, 268)):
    print(f"  Sai số chuẩn AUC (Hanley-McNeil, coi mẫu độc lập) {ten:5}: ±{hanley(a,npos,nneg):.2f} pp")
print(f"  CASIA: 360 video = 30 chủ thể x 12 video; 90 thật = 30x3, 270 giả = 30x9 -> khớp cấu trúc TẬP TEST CHÍNH THỨC")

# ---------------------------------------------------------------- 5. Gate gần như trùng no-gate
tieu_de("5. VÌ SAO GATE KHÔNG TẠO KHÁC BIỆT")
p = .832135
print(f"  Tỷ lệ mở gate p = {p:.4f} (seed 100, epoch 11). L_gate - L_nogate = (1-p)(L_active - L_inactive)")
print(f"  Hệ số (1-p) = {1-p:.4f}; trọng số mỗi mẫu active: 0.25/p = {.25/p:.3f} so với 0.25 của no-gate (x{1/p:.2f})")

# ---------------------------------------------------------------- 6. Hình học dải phổ
tieu_de("6. HÌNH HỌC BA DẢI PHỔ (lưới 80x80, sigma = 0.10)")
u = np.arange(-40, 40)
U, V = np.meshgrid(u, u)
R = np.sqrt(U**2 + V**2) / np.sqrt(2 * 40**2)
C = {"LOW": 1/12, "MID": 1/4, "HIGH": 5/12}
A = {k: np.exp(-(R - c)**2 / (2 * .1**2)) for k, c in C.items()}
for k, c in C.items():
    print(f"  {k:4}: tâm r={c:.3f} = {c*np.sqrt(3200)/80:.3f} chu kỳ/pixel (Nyquist theo trục = 0.5 -> r=0.707)")
xa = R > 5/12 + .2
print(f"  Hệ số Fourier có r > 0.617 (HIGH chỉ còn suy giảm <= 14% mức đỉnh): {100*xa.mean():.1f}% lưới tần số")
print(f"  Suy giảm tại r=0.707 (Nyquist trục), gain 0.65: HIGH nhân {1-.35*np.exp(-(.7071-5/12)**2/.02):.3f}")


def cos(a, b):
    return (a*b).sum() / np.sqrt((a*a).sum() * (b*b).sum())


print(f"  Độ trùng dải (cosine): LOW-MID {cos(A['LOW'],A['MID']):.2f} | MID-HIGH {cos(A['MID'],A['HIGH']):.2f} | LOW-HIGH {cos(A['LOW'],A['HIGH']):.2f}")
P = np.where(R > 0, 1 / np.maximum(R, 1e-9)**2, 0)      # phổ công suất ~1/f^2 của ảnh tự nhiên
g = .775
E = {k: (((1-g)*a)**2 * P).sum() / P.sum() for k, a in A.items()}
print("  Năng lượng AC bị thay đổi với ảnh có phổ 1/f^2, gain 0.775 (MÔ PHỎNG, chưa phải ảnh thật):")
for k, e in E.items():
    print(f"    {k:4}: {100*e:.3f}%  (gấp {e/E['HIGH']:.1f} lần HIGH)")

tieu_de("6b. MÂU THUẪN TÂM DẢI PHỔ: công thức trong bài so với nhãn Hình 2.5 và 3.4 của báo cáo")
for k, c1, c2 in (("LOW", 1/12, .12), ("MID", 1/4, .29), ("HIGH", 5/12, .45)):
    a1, a2 = np.exp(-(R-c1)**2/.02), np.exp(-(R-c2)**2/.02)
    e1, e2 = [(((1-g)*a)**2 * P).sum()/P.sum() for a in (a1, a2)]
    print(f"  {k:4}: bài {c1:.4f} | hình {c2:.2f} | lệch {c2-c1:+.4f} ({100*(c2-c1)/c1:+.0f}%) | năng lượng bị đổi {100*e1:.3f}% -> {100*e2:.3f}%")

# ---------------------------------------------------------------- 7. Bảng đối chiếu bỏ sót
tieu_de("7. CÁC DÒNG BỊ BỎ SÓT Ở NGUỒN [17] (README light-weight-face-anti-spoofing, huấn luyện trên CelebA-Spoof, thử LCC-FASD)")
for ten, auc, mp, gf in (("MN3_large", 92.1, 3.02, .15), ("MN3_large_075", 89.2, 1.86, .10),
                         ("MN3_small", 88.9, 1.0, .04), ("MN3_small_075", 87.9, .6, .03),
                         ("AENet (bài có trích)", 86.8, 11.22, 3.64)):
    print(f"  {ten:22} AUC {auc:5.1f} ({auc-85.99:+.2f} so MAST-PAD) | {mp:5.2f}M ({mp/.434434:5.2f}x) | {gf:.2f} GFLOPs ({gf/.08162:5.2f}x)")
