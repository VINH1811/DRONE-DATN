# -*- coding: utf-8 -*-
"""Hình ĐT2 cho báo cáo tổng hợp, chỉ dùng các mô hình HIỆN TẠI (đã huấn luyện trên AG-ReID.v2).
Đọc: predictions/VN03b-tong/ket_qua_nang_cap.csv, metrics/VN03b-do-cao.csv,
metrics/VN0708-ain-huanluyen-20261018.csv, reports/hinh_so_sanh/so_sanh_bai_goc.csv.
Ghi vào docs/tong_ket_nhom/hinh/.

Chạy từ gốc repo:  python src/hinh_dt2_hien_tai.py
"""
from __future__ import annotations

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from matplotlib import font_manager                  # noqa: E402

RA = "docs/tong_ket_nhom/hinh"
PROT = ["exp1_aerial_to_cctv", "exp2_aerial_to_wearable", "exp4_cctv_to_aerial",
        "exp5_wearable_to_aerial"]
TEN = ["UAV → CCTV", "UAV → kính đeo", "CCTV → UAV", "Kính đeo → UAV"]
XANH, CAM, NGOC, VANG, XAM, MUC, MUC2 = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                         "#9a9993", "#0b0b0b", "#52514e")
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
NHOM = [("ain_imagenet|khong_flip|thuong", "OSNet-AIN (mô hình cho drone)"),
        ("bot_r50|khong_flip|thuong", "BoT ResNet-50"),
        ("ghep_3|flip|thuong", "Ghép 3 mô hình + lật"),
        ("ghep_3|flip|rerank", "Ghép 3 + lật + xếp hạng lại")]
TAC_GIA = ["Swin", "HRNet-18", "SwinV2", "BoT (R50)", "BoT (R50) + Attributes", "MGN (R50)",
           "SBS (R50)", "SBS (R50) + Attributes", "V2E (ViT) - tác giả"]


def xep_hang(k, b, cn, ct, ten_f, nhan):
    rows = [(n, k[k.cau_hinh == c][cn].mean(), "nhom") for c, n in NHOM]
    rows += [("Tác giả · " + m.replace(" - tác giả", "").replace("Attributes", "thuộc tính"),
              b[b.mo_hinh == m][ct].mean(), "tg") for m in TAC_GIA]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(rows))
    mau = []
    for r in rows:
        if r[2] == "nhom":
            mau.append(NGOC if r[0].startswith("Ghép") else XANH)
        else:
            mau.append(CAM if "V2E" in r[0] else "#f2b8a0")
    ax.barh(y, [r[1] for r in rows], color=mau, height=0.7)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.5, i, vn(r[1]), va="center", fontsize=11.5,
                weight="bold" if r[2] == "nhom" else None)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=11.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[2] == "nhom":
            t.set_weight("bold")
    ax.set_xlabel(nhan + " trung bình 4 chiều (%)")
    ax.set_xlim(50, 95)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e5e1")
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(RA, ten_f))
    plt.close(fig)


def do_cao(d):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    mau = [XANH, VANG, CAM, XAM]
    for ax, (cau, tieu_de) in zip(axs, (("ain_imagenet|khong_flip|thuong", "OSNet-AIN (drone)"),
                                        ("ghep_3|flip|thuong", "Ghép 3 mô hình + lật"))):
        x = np.arange(3)
        for p, t, m in zip(PROT, TEN, mau):
            r = d[(d.cau_hinh == cau) & (d.protocol == p)].set_index("do_cao").loc[["thấp", "vừa", "cao"]]
            nhan = p.startswith("exp4")
            ax.errorbar(x, r.rank1, yerr=[r.rank1 - r.ci95_duoi, r.ci95_tren - r.rank1], fmt="-o",
                        color=m, lw=3 if nhan else 1.6, ms=8 if nhan else 5, capsize=4,
                        alpha=1 if nhan else 0.55, label=t)
            if nhan:
                for xi, v in zip(x, r.rank1):
                    ax.text(xi + 0.06, v - 1.6, vn(v), color=m, fontsize=12, weight="bold")
        ax.set_xticks(x, ["Bay thấp", "Bay vừa", "Bay cao"])
        ax.set_title(tieu_de, fontsize=14)
        ax.set_ylim(70, 95)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e5e1")
    axs[0].set_ylabel("Rank-1 (%)")
    axs[1].legend(frameon=False, fontsize=11, loc="lower left", ncol=2)
    fig.savefig(os.path.join(RA, "dt2_do_cao_hien_tai.png"))
    plt.close(fig)


def cung_buoi(k):
    cap = [("OSNet-AIN", "ain_imagenet|khong_flip|thuong"),
           ("BoT ResNet-50", "bot_r50|khong_flip|thuong"),
           ("Ghép 3 mô hình", "ghep_3|khong_flip|thuong")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(cap))
    lay = lambda c: k[(k.cau_hinh == c) & (k.protocol == "exp4_cctv_to_aerial")].rank1.iloc[0]
    a1 = [lay(c) for _, c in cap]
    a2 = [lay(c + "+cung_buoi") for _, c in cap]
    ax.bar(x - 0.19, a1, 0.36, color=XANH, label="So với toàn bộ ảnh drone")
    ax.bar(x + 0.19, a2, 0.36, color=NGOC, label="Chỉ so với người cùng buổi")
    for xi, p, q in zip(x, a1, a2):
        ax.text(xi - 0.19, p + 0.6, vn(p), ha="center", fontsize=12)
        ax.text(xi + 0.19, q + 0.6, vn(q), ha="center", fontsize=12)
        ax.text(xi, 97, f"+{vn(q - p)}", ha="center", fontsize=13, color=CAM, weight="bold")
    ax.set_xticks(x, [t for t, _ in cap])
    ax.set_ylabel("Rank-1 CCTV → UAV (%)")
    ax.set_ylim(60, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=11.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(os.path.join(RA, "dt2_cung_buoi_hien_tai.png"))
    plt.close(fig)


def ban_giao(m):
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6))
    for ax, (p, t) in zip(axs, (("exp4_cctv_to_aerial", "CCTV → UAV, 849 truy vấn"),
                                ("exp5_wearable_to_aerial", "Kính đeo → UAV, 1.121 truy vấn"))):
        for i, (dk, ten) in enumerate((("A", "Chỉ ngoại hình"), ("B", "Ngoại hình + thời gian"))):
            s = m[m.split == f"{p}_phien2_{dk}"].set_index("metric").value
            d, sa, tc = s["ban_giao_dung"], s["ban_giao_sai"], s["ban_giao_tu_choi"]
            y = 1 - i
            ax.barh(y, d, color=XANH, height=0.55)
            ax.barh(y, sa, left=d, color=CAM, height=0.55)
            ax.barh(y, tc, left=d + sa, color=XAM, height=0.55)
            ax.text(d / 2, y, vn(d), color="white", ha="center", va="center", fontsize=12,
                    weight="bold")
            ax.text(d + sa + tc / 2, y, "từ chối " + vn(tc), color="white", ha="center",
                    va="center", fontsize=11.5)
            ax.text(101, y, f"đúng khi giao {vn(s['do_chinh_xac_khi_ban_giao'])}%\n"
                    f"nhầm khi vắng {vn(s['nhan_nham_khi_vang_mat'])}%", va="center", fontsize=10.5)
        ax.set_yticks([1, 0], ["Chỉ ngoại hình", "+ thời gian"])
        ax.set_xlim(0, 128)
        ax.set_xticks([])
        ax.set_title(t, fontsize=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.16, 0.0, "■ giao đúng", color=XANH, fontsize=12)
    fig.text(0.29, 0.0, "■ giao sai", color=CAM, fontsize=12)
    fig.text(0.40, 0.0, "■ từ chối", color=XAM, fontsize=12)
    fig.savefig(os.path.join(RA, "dt2_ban_giao_hien_tai.png"))
    plt.close(fig)


def main():
    for f in glob.glob("C:/Windows/Fonts/times*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})
    k = pd.read_csv("predictions/VN03b-tong/ket_qua_nang_cap.csv", encoding="utf-8-sig")
    b = pd.read_csv("reports/hinh_so_sanh/so_sanh_bai_goc.csv")
    xep_hang(k, b, "rank1", "Rank1", "dt2_xep_hang_rank1.png", "Rank-1")
    xep_hang(k, b, "mAP", "mAP", "dt2_xep_hang_map.png", "mAP")
    do_cao(pd.read_csv("metrics/VN03b-do-cao.csv", encoding="utf-8-sig"))
    cung_buoi(k)
    ban_giao(pd.read_csv("metrics/VN0708-ain-huanluyen-20261018.csv", encoding="utf-8-sig"))
    print("xong")


if __name__ == "__main__":
    main()
