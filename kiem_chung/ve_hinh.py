# -*- coding: utf-8 -*-
"""Vẽ các hình trong README từ số liệu có sẵn trong repo. Chạy: python ve_hinh.py"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

H = os.path.dirname(os.path.abspath(__file__))
RA = os.path.join(os.path.dirname(H), "hinh")
XANH, CAM, XAM = "#257de0", "#f47230", "#878787"
MUC, PHU, LUOI = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": MUC, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": PHU, "xtick.color": PHU, "ytick.color": MUC, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "xtick.major.size": 0, "ytick.major.size": 0, "figure.dpi": 160, "savefig.facecolor": "white"})
doc = lambda f: open(os.path.join(H, f), encoding="utf-8").read().splitlines()


def luu(fig, ten):
    fig.savefig(os.path.join(RA, ten), bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def luoi(ax, truc="x"):
    ax.grid(axis=truc, color=LUOI, lw=1)
    ax.set_axisbelow(True)


def cham(ax, x, y, mau, **k):
    ax.scatter(x, y, s=70, color=mau, edgecolor="white", linewidth=1.5, zorder=3, **k)


def tach(v, i, gan):
    """Đẩy lên/xuống các chấm gần trùng nhau để thấy đủ số lượt."""
    v, y, cu, n = sorted(v), [], -np.inf, 0
    for x in v:
        n = n + 1 if x - cu < gan else 0
        y.append(i + (0, -.24, .24, -.48)[n])
        cu = x
    return v, y


def pho():
    """Trường lọc phổ đúng công thức trong notebook 22, thử trên hoa văn tổng hợp."""
    n, s, g = 80, .10, .65
    y, x = np.mgrid[:n, :n] - n // 2
    r = np.hypot(x, y) / np.sqrt(2 * (n // 2) ** 2)
    anh = .5 + .5 * np.cos(np.pi * (x ** 2 + y ** 2) / n)
    F = np.fft.fftshift(np.fft.fft2(anh, norm="ortho"))
    mau = LinearSegmentedColormap.from_list("x", ["#ffffff", "#9cc6f5", XANH, "#0b3d78"])
    fig, ax = plt.subplots(2, 4, figsize=(10.5, 5.4))
    ax[0, 0].axis("off")
    ax[0, 0].text(.5, .5, "Hàng trên: phần phổ bị giảm\n(càng đậm càng giảm nhiều,\ntâm ô là tần số thấp)\n\nHàng dưới: ảnh thay đổi ở đâu\n(càng đậm càng thay đổi nhiều)",
                  ha="center", va="center", color=PHU, fontsize=10.5)
    ax[1, 0].imshow(anh, cmap="gray")
    ax[1, 0].set_title("Hoa văn gốc", fontsize=11)
    kq = []
    for c in (1 / 12, 1 / 4, 5 / 12):
        t = 1 - (1 - g) * np.exp(-((r - c) ** 2) / (2 * s ** 2))
        t[n // 2, n // 2] = 1
        kq.append((t, np.clip(np.fft.ifft2(np.fft.ifftshift(F * t), norm="ortho").real, 0, 1)))
    dmax = max(np.abs(v - anh).max() for _, v in kq)
    for j, ((t, v), ten) in enumerate(zip(kq, ("Dải thấp, tâm 1/12", "Dải giữa, tâm 1/4", "Dải cao, tâm 5/12")), 1):
        ax[0, j].imshow(1 - t, cmap=mau, vmin=0, vmax=1 - g)
        ax[0, j].set_title(ten, fontsize=11)
        ax[1, j].imshow(np.abs(v - anh), cmap=mau, vmin=0, vmax=dmax)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.text(.5, .01, "Hoa văn do máy tính tạo ra, không phải ảnh khuôn mặt. Độ rộng dải σ = 0,10, hệ số giữ lại 0,65.", ha="center", color=PHU, fontsize=9.5)
    luu(fig, "pho_fourier.png")


TEN = ["CE-only", "Clean+Aux", "WBST", "Không cổng", "MAST-PAD"]


def auc():
    lcc, cas = {t: [] for t in TEN}, {t: [] for t in TEN}
    for l in doc("ket_qua_artifact.txt"):
        m = re.match(r"(CE-only|Clean\+Aux|MAST w/o Gate|MAST-PAD|WBST \(σ=1/18\))\s+s(\d+) \| LCC\s+([\d.]+) \|", l)
        if m:
            lcc[{"MAST w/o Gate": "Không cổng", "WBST (σ=1/18)": "WBST"}.get(m[1], m[1])].append(float(m[3]))
    for l in doc("ket_qua_casia_sua_loi.txt"):
        m = re.match(r"(CE-only|Clean\+Aux|WBST|Không gate|MAST-PAD)\s+(\d{3}) \|\s*[\d.]+ \|\s*([\d.]+) \|", l)
        if m:
            cas[{"Không gate": "Không cổng"}.get(m[1], m[1])].append(float(m[3]))
    assert sum(map(len, lcc.values())) == 17 and sum(map(len, cas.values())) == 17
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for a, d, t in zip(ax, (lcc, cas), ("LCC-FASD", "CASIA-FASD (30 người trong tập test)")):
        for i, k in enumerate(TEN):
            a.plot([min(d[k]), max(d[k])], [i, i], color="#b9d5f6", lw=4, solid_capstyle="round", zorder=2)
            cham(a, *tach(d[k], i, .13 if a is ax[0] else .2), XANH)
        luoi(a)
        a.set_title(t)
        a.set_xlabel("AUC (%), càng cao càng tốt")
        a.set_ylim(4.6, -.6)
        a.spines["bottom"].set_visible(False)
    ax[0].set_yticks(range(5), [f"{k}\n({len(lcc[k])} seed)" for k in TEN])
    fig.tight_layout(w_pad=3)
    luu(fig, "auc_theo_seed.png")


def diem():
    d = {t: pd.read_csv(f"{H}/artifact_goc/notebook_20__casia_eval_wbst_mast_seeds__runs__R7_SC_FULL_crop15_s101__{t}__video_predictions.csv") for t in ("train", "test")}
    d = {t: v[v.scorable.astype(bool) & (v.valid_frames >= 4) & v.video_score.notna()] for t, v in d.items()}
    te, tr = d["test"], d["train"]
    cu, moi = te.threshold.iloc[0], np.percentile(tr[tr.binary_label == 0].video_score, 20)
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5), sharex=True)
    bins = np.arange(np.floor(te.video_score.min()), np.ceil(te.video_score.max()) + 1)
    for a, y, mau, ten in ((ax[0], 0, XANH, "Người thật"), (ax[1], 1, CAM, "Giả mạo")):
        v = te[te.binary_label == y].video_score
        a.hist(v, bins=bins, color=mau, rwidth=.92)
        qua = [100 * (v >= t).mean() for t in (cu, moi)]
        a.set_title(f"{ten} ({len(v)} video): được cho qua {qua[0]:.0f}% ở ngưỡng cũ, {qua[1]:.0f}% ở ngưỡng mới", fontsize=11.5)
        luoi(a, "y")
        a.tick_params(axis="y", labelcolor=PHU)
        a.set_ylabel("Số video")
        a.margins(y=.12)
        for t in (cu, moi):
            a.axvline(t, color=PHU, lw=1.5, ls=(0, (6, 4)))
    tren = ax[0].get_ylim()[1]
    for t, k in ((cu, "Ngưỡng cũ"), (moi, "Ngưỡng mới")):
        ax[0].text(t - .12, tren * .97, f"{k} {t:.2f}".replace(".", ","), ha="right", va="top", color=MUC, fontsize=10,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax[1].set_xlabel("Điểm số của mạng (bên phải: giống người thật hơn)")
    fig.tight_layout()
    luu(fig, "phan_bo_diem.png")


def nguong():
    s = "\n".join(doc("ket_qua_hieu_chinh.txt"))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.9), sharex=True, sharey=True)
    for a, bo in zip(ax, ("CASIA", "LCC")):
        k = s[s.index(f"{bo}: ngưỡng nguồn APCER"):]
        cu = [float(x) for x in re.search(r"APCER ([\d.]+) BPCER ([\d.]+) ACER ([\d.]+)", k).groups()]
        moi = [float(x) for x in re.search(r"chỉ người thật, BPCER mục tiêu 20%: APCER\s+([\d.]+) BPCER\s+([\d.]+) ACER\s+([\d.]+)", k).groups()]
        for i, (x, y) in enumerate(zip(cu, moi)):
            a.plot([x, y], [i, i], color="#d6d6d6", lw=3, zorder=1)
            cham(a, [x], [i], XAM, label="Ngưỡng cũ" if i == 0 else None)
            cham(a, [y], [i], XANH, label="Chỉnh bằng ảnh người thật" if i == 0 else None)
            for v, o in ((x, y), (y, x)):
                a.annotate(f"{v:.1f}%".replace(".", ","), (v, i), xytext=(9 if v > o else -9, 0), textcoords="offset points",
                           ha="left" if v > o else "right", va="center", fontsize=10)
        luoi(a)
        a.set_title(f"{bo}-FASD")
        a.set_xlim(-9, 75)
        a.set_ylim(2.5, -.5)
        a.set_xlabel("Tỷ lệ lỗi (%), càng thấp càng tốt")
        a.spines["bottom"].set_visible(False)
    ax[0].set_yticks(range(3), ["Giả mạo lọt qua\n(APCER)", "Người thật bị từ chối\n(BPCER)", "Trung bình hai lỗi\n(ACER)"])
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    luu(fig, "chinh_nguong.png")


def hoc_lai():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True, sharey=True)
    doi = {"CleanAux": "Clean+Aux", "CE": "CE-only", "NoGate": "Không cổng", "MAST": "MAST-PAD"}
    for a, bo in zip(ax, ("casia", "lcc")):
        d = {t: [] for t in TEN}
        for l in doc(f"ket_qua_lop_cuoi_{bo}.txt"):
            m = re.match(r"(CE|CleanAux|WBST|NoGate|MAST)\s+(\d{3}) \|.*\| ([+-][\d.]+)$", l)
            if m:
                d[doi.get(m[1], m[1])].append(float(m[3]))
        assert sum(map(len, d.values())) == 17
        for i, k in enumerate(TEN):
            cham(a, *tach(d[k], i, .32), CAM if k == "CE-only" else XANH, label={0: "Không có nhãn phụ", 1: "Có nhãn phụ"}.get(i))
        a.axvline(5, color=PHU, lw=1.5, ls=(0, (6, 4)))
        a.text(5.15, -.62, "Mốc cần đạt: 5 điểm", color=MUC, fontsize=10, va="center")
        luoi(a)
        dat = sum(v >= 5 for t in d.values() for v in t)
        a.set_title(f"{bo.upper()}-FASD: {dat}/17 lượt đạt", pad=12)
        a.set_xlabel("ACER giảm thêm so với chỉ chỉnh ngưỡng (điểm)")
        a.set_ylim(4.5, -.9)
        a.set_xlim(-.7, 14)
        a.spines["bottom"].set_visible(False)
    ax[0].set_yticks(range(5), TEN)
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    luu(fig, "hoc_lai_lop_cuoi.png")


def so_nguoi():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    for a, bo, nen in zip(ax, ("casia", "lcc"), (31.5, 28.7)):
        q = np.array([[float(x) for x in m.groups()] for l in doc(f"ket_qua_lop_cuoi_{bo}.txt")
                      if (m := re.match(r"\s+(\d+) người: mốc\s+([\d.]+) \| học lại\s+([\d.]+)", l))])
        i = np.arange(len(q))
        a.axhline(nen, color=PHU, lw=1.5, ls=(0, (6, 4)))
        a.text(i[-1] + .1, nen + .5, f"Giữ ngưỡng cũ {nen}%".replace(".", ","), ha="right", va="bottom", fontsize=10)
        for c, mau, ten in ((1, XANH, "Chỉ chỉnh ngưỡng"), (2, CAM, "Học lại lớp cuối")):
            a.plot(i, q[:, c], color=mau, lw=2, zorder=2)
            cham(a, i, q[:, c], mau, label=ten)
            a.annotate(f"{q[-1, c]:.1f}%".replace(".", ","), (i[-1], q[-1, c]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=10)
        a.set_xticks(i, [f"{int(x)}" for x in q[:, 0]])
        a.set_xlim(-.3, i[-1] + .75)
        a.set_ylim(0, 42)
        a.tick_params(axis="y", labelcolor=PHU, labelleft=True)
        luoi(a, "y")
        a.set_title(f"{bo.upper()}-FASD")
        a.set_xlabel("Số người được chụp ở nơi mới")
    ax[0].set_ylabel("ACER (%), càng thấp càng tốt")
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    luu(fig, "so_nguoi.png")


if __name__ == "__main__":
    os.makedirs(RA, exist_ok=True)
    for f in (pho, auc, diem, nguong, hoc_lai, so_nguoi):
        f()
        print("đã vẽ", f.__name__)
