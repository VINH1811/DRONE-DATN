# -*- coding: utf-8 -*-
"""Hình và sơ đồ cho báo cáo đối chiếu VN-03b với bài gốc AG-ReID.v2.
Đọc predictions/VN03b-tong/ket_qua_nang_cap.csv và reports/hinh_so_sanh/so_sanh_bai_goc.csv.

Chạy từ gốc repo:  python src/bao_cao_doi_chieu.py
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
from matplotlib.patches import FancyBboxPatch        # noqa: E402

RA = "reports/hinh_vn03b"
PROT = ["exp1_aerial_to_cctv", "exp2_aerial_to_wearable", "exp4_cctv_to_aerial",
        "exp5_wearable_to_aerial"]
CHIEU = ["A→C", "A→W", "C→A", "W→A"]
TEN = ["UAV → CCTV", "UAV → kính đeo", "CCTV → UAV", "Kính đeo → UAV"]
XANH, CAM, NGOC, VANG, XAM, MUC, MUC2, NEN = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                              "#9a9993", "#0b0b0b", "#52514e", "#f3f2ee")
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")

NHOM = [("ain_dangguon|khong_flip|thuong", "OSNet zero-shot (VN-03)"),
        ("ain_imagenet|khong_flip|thuong", "OSNet-AIN có huấn luyện"),
        ("bot_r50|khong_flip|thuong", "BoT ResNet-50 tái lập"),
        ("ghep_3|flip|thuong", "Ghép 3 mô hình + lật"),
        ("ghep_3|flip|rerank", "Ghép 3 + lật + xếp hạng lại")]
TAC_GIA = ["Swin", "HRNet-18", "SwinV2", "BoT (R50)", "BoT (R50) + Attributes", "MGN (R50)",
           "SBS (R50)", "SBS (R50) + Attributes", "V2E (ViT) - tác giả"]


def hop(ax, x, y, w, h, fc, ec="none", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw))


def mui(ax, p0, p1):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=MUC2, lw=1.8))


def so_do_quy_trinh():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.set_axis_off()
    o = [(0.1, "Dữ liệu AG-ReID.v2", "train: 807 danh tính,\n51.530 ảnh\ntest: 4 protocol gốc", XAM),
         (2.7, "Huấn luyện", "OSNet-AIN (ImageNet)\nOSNet-AIN (học tiếp)\nBoT ResNet-50", XANH),
         (5.3, "Trích đặc trưng", "query và gallery\ncủa 4 protocol\n(không dùng khi train)", XANH),
         (7.9, "Nâng cấp", "ghép 3 mô hình\nlật ảnh\nxếp hạng lại", NGOC),
         (10.5, "Chấm điểm", "Rank-1, mAP\nkhoảng tin cậy\n95%", CAM)]
    w = 2.3
    for x, a_, b_, m in o:
        hop(ax, x, 2.9, w, 2.0, m)
        ax.text(x + w / 2, 4.5, a_, ha="center", va="center", color="white", fontsize=14,
                weight="bold")
        ax.text(x + w / 2, 3.65, b_, ha="center", va="center", color="white", fontsize=11.5)
    for x in (2.4, 5.0, 7.6, 10.2):
        mui(ax, (x, 3.9), (x + 0.3, 3.9))
    hop(ax, 3.0, 0.3, 5.2, 1.9, NEN, ec=CAM, lw=1.5)
    ax.text(5.6, 1.75, "Bài gốc (Bảng VI)", ha="center", fontsize=14, weight="bold", color=CAM)
    ax.text(5.6, 0.95, "9 mô hình, đều huấn luyện trên train AG-ReID.v2\n"
            "số liệu chép nguyên văn, có ghi nguồn", ha="center", va="center", fontsize=11.5,
            color=MUC)
    hop(ax, 8.6, 0.3, 4.2, 1.9, NEN, ec=MUC2, lw=1.5)
    ax.text(10.7, 1.75, "Đối chiếu", ha="center", fontsize=14, weight="bold", color=MUC)
    ax.text(10.7, 0.95, "cùng tập test, cùng cách chấm\nso từng chiều, từng chỉ số",
            ha="center", va="center", fontsize=11.5, color=MUC)
    mui(ax, (11.65, 2.9), (11.2, 2.25))
    mui(ax, (8.2, 1.25), (8.6, 1.25))
    fig.savefig(os.path.join(RA, "d1_quy_trinh.png"))
    plt.close(fig)


def bang_xep_hang(k, b, cot_n, cot_t, ten_f, nhan):
    rows = []
    for c, n in NHOM:
        rows.append((n, k[k.cau_hinh == c][cot_n].mean(), "nhom"))
    for m in TAC_GIA:
        rows.append(("Tác giả · " + m.replace(" - tác giả", "").replace("Attributes", "thuộc tính"),
                     b[b.mo_hinh == m][cot_t].mean(), "tacgia"))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.arange(len(rows))
    mau = [(XANH if r[2] == "nhom" else "#f2b8a0") for r in rows]
    for i, r in enumerate(rows):
        if "V2E" in r[0]:
            mau[i] = CAM
        if r[0].startswith("Ghép"):
            mau[i] = NGOC
    ax.barh(y, [r[1] for r in rows], color=mau, height=0.7)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.8, i, vn(r[1]), va="center", fontsize=11.5,
                weight="bold" if r[2] == "nhom" else None, color=MUC)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=11.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[2] == "nhom":
            t.set_weight("bold")
    ax.set_xlabel(nhan + " trung bình 4 chiều (%)")
    ax.set_xlim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e5e1")
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(RA, ten_f))
    plt.close(fig)


def heatmap_chenh(k, b):
    v2 = b[b.mo_hinh == "V2E (ViT) - tác giả"].set_index("chieu")
    bot = b[b.mo_hinh == "BoT (R50)"].set_index("chieu")
    hang = [("BoT tái lập − BoT tác giả · Rank-1", "bot_r50|khong_flip|thuong", "rank1", bot, "Rank1"),
            ("BoT tái lập − BoT tác giả · mAP", "bot_r50|khong_flip|thuong", "mAP", bot, "mAP"),
            ("Ghép 3 + lật − V2E · Rank-1", "ghep_3|flip|thuong", "rank1", v2, "Rank1"),
            ("Ghép 3 + lật − V2E · mAP", "ghep_3|flip|thuong", "mAP", v2, "mAP"),
            ("Ghép 3 + xếp hạng lại − V2E · Rank-1", "ghep_3|flip|rerank", "rank1", v2, "Rank1"),
            ("Ghép 3 + xếp hạng lại − V2E · mAP", "ghep_3|flip|rerank", "mAP", v2, "mAP")]
    M = np.zeros((len(hang), 4))
    for i, (_, c, cn, ref, ct) in enumerate(hang):
        d = k[k.cau_hinh == c].set_index("protocol")
        M[i] = [d.loc[p, cn] - ref.loc[ch, ct] for p, ch in zip(PROT, CHIEU)]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.imshow(M, cmap="RdYlGn", vmin=-9, vmax=9, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(4):
            ax.text(j, i, ("+" if M[i, j] > 0 else "") + vn(M[i, j]), ha="center", va="center",
                    fontsize=13, weight="bold", color=MUC)
    ax.set_xticks(range(4), TEN, fontsize=12)
    ax.set_yticks(range(len(hang)), [h[0] for h in hang], fontsize=12)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(os.path.join(RA, "h6_chenh_lech.png"))
    plt.close(fig)


def so_do_lua_chon():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.6)
    ax.set_axis_off()
    o = [(0.2, "Trên drone", "OSNet-AIN có huấn luyện", "11 MB · Rank-1 80,1%\nnhẹ hơn BoT ResNet-50\nkhoảng 10 lần", XANH),
         (4.5, "Máy chủ mặt đất", "Ghép 3 mô hình + lật", "Rank-1 87,7% · mAP 80,2%\nvượt mọi mô hình cơ sở\ncủa tác giả", NGOC),
         (8.8, "Xếp danh sách ứng viên", "Ghép 3 + xếp hạng lại", "mAP 86,8%, cao hơn V2E\ndùng khi người duyệt\nxem cả danh sách", CAM)]
    for x, a, b, c, m in o:
        hop(ax, x, 0.3, 4.0, 4.0, "white", ec=m, lw=2)
        ax.add_patch(plt.Rectangle((x, 3.5), 4.0, 0.8, color=m))
        ax.text(x + 2.0, 3.9, a, ha="center", va="center", fontsize=15, color="white",
                weight="bold")
        ax.text(x + 2.0, 2.85, b, ha="center", va="center", fontsize=14, color=m, weight="bold")
        ax.text(x + 2.0, 1.55, c, ha="center", va="center", fontsize=12.5, color=MUC)
    fig.savefig(os.path.join(RA, "d2_lua_chon.png"))
    plt.close(fig)


def main():
    for f in glob.glob("C:/Windows/Fonts/times*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})
    os.makedirs(RA, exist_ok=True)
    k = pd.read_csv("predictions/VN03b-tong/ket_qua_nang_cap.csv", encoding="utf-8-sig")
    b = pd.read_csv("reports/hinh_so_sanh/so_sanh_bai_goc.csv")
    so_do_quy_trinh()
    bang_xep_hang(k, b, "rank1", "Rank1", "h5_xep_hang_rank1.png", "Rank-1")
    bang_xep_hang(k, b, "mAP", "mAP", "h5_xep_hang_map.png", "mAP")
    heatmap_chenh(k, b)
    so_do_lua_chon()
    print("xong")


if __name__ == "__main__":
    main()
