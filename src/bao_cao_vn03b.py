# -*- coding: utf-8 -*-
"""Hình và bảng cho báo cáo VN-03b: tái lập kết quả bài gốc AG-ReID.v2 và nâng cấp của nhóm.
Đọc predictions/VN03b-tong/ket_qua_nang_cap.csv (eval_nang_cap.py) và
reports/hinh_so_sanh/so_sanh_bai_goc.csv (Bảng VI bài gốc). Không gõ lại số nào.

Chạy từ gốc repo:  python src/bao_cao_vn03b.py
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

RA = "reports/hinh_vn03b"
PROT = ["exp1_aerial_to_cctv", "exp2_aerial_to_wearable", "exp4_cctv_to_aerial",
        "exp5_wearable_to_aerial"]
CHIEU = ["A→C", "A→W", "C→A", "W→A"]
TEN = ["UAV → CCTV", "UAV → kính đeo", "CCTV → UAV", "Kính đeo → UAV"]
XANH, CAM, NGOC, VANG, XAM, MUC, MUC2 = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                         "#9a9993", "#0b0b0b", "#52514e")
vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")


def lay(k, cau, cot="rank1"):
    d = k[k.cau_hinh == cau].set_index("protocol")
    return np.array([d.loc[p, cot] for p in PROT])


def tg(b, mh, cot):
    return np.array([b[(b.mo_hinh == mh) & (b.chieu == c)][cot].iloc[0] for c in CHIEU])


def main():
    for f in glob.glob("C:/Windows/Fonts/times*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})
    os.makedirs(RA, exist_ok=True)
    k = pd.read_csv("predictions/VN03b-tong/ket_qua_nang_cap.csv", encoding="utf-8-sig")
    b = pd.read_csv("reports/hinh_so_sanh/so_sanh_bai_goc.csv")

    # Hình 1: tái lập BoT — nhóm (có KTC) so với tác giả
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for j, (cot, ten_c, cot_tg) in enumerate((("rank1", "Rank-1 (%)", "Rank1"),
                                              ("mAP", "mAP (%)", "mAP"))):
        v = lay(k, "bot_r50|khong_flip|thuong", cot)
        lo = lay(k, "bot_r50|khong_flip|thuong", f"{cot}_ci95_duoi")
        hi = lay(k, "bot_r50|khong_flip|thuong", f"{cot}_ci95_tren")
        t = tg(b, "BoT (R50)", cot_tg)
        x = np.arange(4)
        ax[j].errorbar(x - 0.12, v, yerr=[v - lo, hi - v], fmt="o", color=XANH, ms=9, capsize=5,
                       lw=2, label="Nhóm tái lập (KTC 95%)")
        ax[j].plot(x + 0.12, t, "D", color=CAM, ms=9, label="Tác giả công bố")
        for xi, a_, c_ in zip(x, v, t):
            ax[j].text(xi - 0.12, a_ - 3.2, vn(a_), ha="center", fontsize=11, color=XANH)
            ax[j].text(xi + 0.12, c_ + 1.8, vn(c_), ha="center", fontsize=11, color=CAM)
        ax[j].set_xticks(x, [t.replace(" → ", "\n→ ") for t in TEN], fontsize=11.5)
        ax[j].set_ylabel(ten_c)
        ax[j].set_ylim(64, 92)
        ax[j].set_xlim(-0.5, 3.5)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].grid(axis="y", color="#e6e5e1")
    ax[0].legend(frameon=False, fontsize=11.5, loc="lower left")
    fig.savefig(os.path.join(RA, "h1_tai_lap_bot.png"))
    plt.close(fig)

    # Hình 2: các mức, Rank-1 và mAP, điều kiện như bài gốc (không dùng thông tin thời gian)
    muc = [("ain_dangguon|khong_flip|thuong", "Nhóm · OSNet zero-shot (VN-03)", XAM),
           ("ain_imagenet|khong_flip|thuong", "Nhóm · OSNet có huấn luyện", "#8fb8ea"),
           ("bot_r50|khong_flip|thuong", "Nhóm · BoT ResNet-50 tái lập", XANH),
           ("ghep_3|flip|rerank", "Nhóm · ghép 3 + lật + xếp hạng lại", NGOC)]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8.6), sharex=True)
    for j, (cot, cot_tg, ten_c) in enumerate((("rank1", "Rank1", "Rank-1 (%)"),
                                              ("mAP", "mAP", "mAP (%)"))):
        x = np.arange(4)
        w = 0.15
        nhom = [(lay(k, c, cot), n, m) for c, n, m in muc] + \
               [(tg(b, "V2E (ViT) - tác giả", cot_tg), "Tác giả · V2E (mô hình tốt nhất)", CAM)]
        for i, (v, n, m) in enumerate(nhom):
            xs = x + (i - 2) * w
            ax[j].bar(xs, v, w * 0.92, color=m, label=n)
            for xi, vi in zip(xs, v):
                ax[j].text(xi, vi + 1, vn(vi), ha="center", fontsize=9.5, color=MUC2)
        ax[j].set_ylabel(ten_c)
        ax[j].set_ylim(0, 102)
        ax[j].spines[["top", "right"]].set_visible(False)
        ax[j].grid(axis="y", color="#e6e5e1")
        ax[j].set_axisbelow(True)
    ax[1].set_xticks(np.arange(4), TEN, fontsize=13)
    ax[0].legend(frameon=False, fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.savefig(os.path.join(RA, "h2_cac_muc.png"))
    plt.close(fig)

    # Hình 3: từng bước cải tiến, trung bình 4 chiều
    buoc = [("Zero-shot\n(VN-03)", "ain_dangguon|khong_flip|thuong"),
            ("+ huấn luyện\nOSNet", "ain_imagenet|khong_flip|thuong"),
            ("BoT\nResNet-50", "bot_r50|khong_flip|thuong"),
            ("+ ghép 3\nmô hình", "ghep_3|khong_flip|thuong"),
            ("+ lật ảnh", "ghep_3|flip|thuong"),
            ("+ xếp hạng\nlại", "ghep_3|flip|rerank"),
            ("+ lọc cùng\nbuổi*", "ghep_3|flip|thuong+cung_buoi")]
    r1 = [lay(k, c, "rank1").mean() for _, c in buoc]
    mp = [lay(k, c, "mAP").mean() for _, c in buoc]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(buoc))
    ax.plot(x, r1, "-o", color=XANH, lw=2.4, ms=8, label="Rank-1 trung bình 4 chiều")
    ax.plot(x, mp, "-s", color=NGOC, lw=2.4, ms=8, label="mAP trung bình 4 chiều")
    for xi, a_, c_ in zip(x, r1, mp):
        ax.text(xi, a_ + 3, vn(a_), ha="center", fontsize=11.5, color=XANH)
        ax.text(xi, c_ - 6, vn(c_), ha="center", fontsize=11.5, color=NGOC)
    v2r = tg(b, "V2E (ViT) - tác giả", "Rank1").mean()
    v2m = tg(b, "V2E (ViT) - tác giả", "mAP").mean()
    ax.axhline(v2r, color=CAM, ls="--", lw=1.3)
    ax.text(6.45, v2r + 1.2, f"V2E tác giả: Rank-1 {vn(v2r)}", fontsize=11, color=CAM, ha="right")
    ax.axhline(v2m, color=CAM, ls=":", lw=1.3)
    ax.text(0.2, v2m + 1.2, f"V2E tác giả: mAP {vn(v2m)}", fontsize=11, color=CAM)
    ax.axvspan(5.5, 6.5, color=VANG, alpha=0.15)
    ax.set_xticks(x, [t for t, _ in buoc], fontsize=11.5)
    ax.set_ylabel("%")
    ax.set_ylim(0, 102)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e1")
    ax.legend(frameon=False, fontsize=11.5, loc="lower right")
    fig.savefig(os.path.join(RA, "h3_tung_buoc.png"))
    plt.close(fig)

    # Hình 4: lợi ích của lọc cùng buổi khi mô hình yếu và khi mô hình mạnh (CCTV → UAV)
    cap = [("OSNet zero-shot", "ain_dangguon|khong_flip|thuong"),
           ("OSNet có huấn luyện", "ain_imagenet|khong_flip|thuong"),
           ("BoT ResNet-50", "bot_r50|khong_flip|thuong"),
           ("Ghép 3 mô hình", "ghep_3|khong_flip|thuong")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(4)
    a1 = [lay(k, c)[2] for _, c in cap]
    a2 = [lay(k, c + "+cung_buoi")[2] for _, c in cap]
    ax.bar(x - 0.19, a1, 0.36, color=XANH, label="Toàn bộ gallery")
    ax.bar(x + 0.19, a2, 0.36, color=NGOC, label="Chỉ người cùng buổi")
    for xi, p, q in zip(x, a1, a2):
        ax.text(xi - 0.19, p + 1, vn(p), ha="center", fontsize=11)
        ax.text(xi + 0.19, q + 1, vn(q), ha="center", fontsize=11)
        ax.text(xi, 103, f"+{vn(q - p)}", ha="center", fontsize=12.5, color=CAM, weight="bold")
    ax.set_xticks(x, [t for t, _ in cap])
    ax.set_ylabel("Rank-1 CCTV → UAV (%)")
    ax.set_ylim(0, 112)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", fontsize=11.5, ncol=2, bbox_to_anchor=(0.5, 1.16))
    fig.savefig(os.path.join(RA, "h4_cung_buoi.png"))
    plt.close(fig)

    # bảng tổng hợp cho báo cáo
    hang = []
    for c, n in [("ain_dangguon|khong_flip|thuong", "OSNet-AIN zero-shot (VN-03)"),
                 ("ain_tiep|khong_flip|thuong", "OSNet-AIN huấn luyện tiếp từ checkpoint nhóm"),
                 ("ain_imagenet|khong_flip|thuong", "OSNet-AIN huấn luyện từ ImageNet"),
                 ("bot_r50|khong_flip|thuong", "BoT ResNet-50 tái lập"),
                 ("ghep_2osnet|flip|thuong", "Ghép 2 OSNet + lật"),
                 ("ghep_3|flip|thuong", "Ghép 3 mô hình + lật"),
                 ("ghep_3|flip|rerank", "Ghép 3 + lật + xếp hạng lại"),
                 ("ghep_3|flip|thuong+cung_buoi", "Ghép 3 + lật + lọc cùng buổi (*)")]:
        r, m = lay(k, c, "rank1"), lay(k, c, "mAP")
        hang.append([n] + [f"{vn(a)} / {vn(bb)}" for a, bb in zip(r, m)])
    for mh in ("BoT (R50)", "SBS (R50) + Attributes", "V2E (ViT) - tác giả"):
        r, m = tg(b, mh, "Rank1"), tg(b, mh, "mAP")
        hang.append([f"Tác giả · {mh.replace(' - tác giả', '')}"] +
                    [f"{vn(a)} / {vn(bb)}" for a, bb in zip(r, m)])
    pd.DataFrame(hang, columns=["Cấu hình"] + TEN).to_csv(os.path.join(RA, "bang_tong_hop.csv"),
                                                         index=False, encoding="utf-8-sig")
    print(pd.DataFrame(hang, columns=["Cấu hình"] + TEN).to_string(index=False))


if __name__ == "__main__":
    main()
