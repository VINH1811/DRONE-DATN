# -*- coding: utf-8 -*-
"""So sánh kết quả VN-03 (zero-shot, pipeline của nhóm) với bảng kết quả của bài gốc
AG-ReID.v2 (Nguyen et al., IEEE TIFS 2024; arXiv 2401.02634v2, Bảng VI).

Số của bài gốc chép tay từ Bảng VI, ghi kèm nguồn trong CSV. Số của nhóm đọc từ
metrics/ket_qua_chuan.csv (không gõ lại).

Chạy từ gốc repo:  python src/so_sanh_bai_goc.py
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

RA = "reports/hinh_so_sanh"
NGUON = "Nguyen et al., AG-ReID.v2, IEEE TIFS 19:2896-2908 (2024); arXiv 2401.02634v2, Table VI"
CHIEU = ["A→C", "A→W", "C→A", "W→A"]
TEN = {"A→C": "UAV → CCTV", "A→W": "UAV → kính đeo", "C→A": "CCTV → UAV", "W→A": "Kính đeo → UAV"}
PROT = {"A→C": "exp1_aerial_to_cctv", "A→W": "exp2_aerial_to_wearable",
        "C→A": "exp4_cctv_to_aerial", "W→A": "exp5_wearable_to_aerial"}
# Bảng VI: (mAP, Rank-1) theo thứ tự A→C, A→W, C→A, W→A. Mô hình huấn luyện trên tập train
# AG-ReID.v2 (807 danh tính).
BAI_GOC = {
    "Swin": [(57.66, 68.76), (56.15, 68.49), (57.70, 68.80), (53.90, 64.40)],
    "HRNet-18": [(65.07, 75.21), (66.17, 76.26), (66.16, 76.25), (66.17, 76.25)],
    "SwinV2": [(66.09, 76.44), (69.09, 80.08), (62.14, 77.11), (65.61, 74.53)],
    "MGN (R50)": [(70.17, 82.09), (78.66, 88.14), (72.41, 84.21), (73.73, 84.06)],
    "BoT (R50)": [(71.49, 80.73), (75.98, 86.06), (69.67, 79.46), (72.41, 82.69)],
    "BoT (R50) + Attributes": [(72.19, 81.43), (76.68, 86.66), (70.37, 80.15), (73.11, 83.29)],
    "SBS (R50)": [(72.04, 81.96), (78.94, 88.14), (73.89, 84.10), (75.01, 84.66)],
    "SBS (R50) + Attributes": [(72.74, 82.56), (79.64, 88.74), (74.59, 84.80), (75.71, 85.26)],
    "V2E (ViT) - tác giả": [(80.72, 88.77), (84.85, 93.62), (78.51, 87.86), (80.11, 88.61)],
}
XANH, CAM, NGOC, XAM, MUC2 = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993", "#52514e"


def main():
    for f in glob.glob("C:/Windows/Fonts/times*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})
    os.makedirs(RA, exist_ok=True)

    k = pd.read_csv("metrics/ket_qua_chuan.csv", encoding="utf-8-sig")
    dong = []
    for mo_hinh, so in BAI_GOC.items():
        for c, (m, r) in zip(CHIEU, so):
            dong.append({"nguon": "bai_goc", "mo_hinh": mo_hinh, "huan_luyen": "train AG-ReID.v2",
                         "chieu": c, "mAP": m, "Rank1": r, "trich_dan": NGUON})
    for mh, ten in (("osnet_ain_x1_0_dangguon", "OSNet-AIN đa nguồn (nhóm)"),
                    ("osnet_x1_0_msmt17", "OSNet MSMT17 (nhóm)")):
        for c in CHIEU:
            sel = k[(k.model == mh) & (k.split == PROT[c])].set_index("metric")
            dong.append({"nguon": "nhom", "mo_hinh": ten, "huan_luyen": "không (zero-shot)",
                         "chieu": c, "mAP": float(sel.loc["mAP", "value"]),
                         "Rank1": float(sel.loc["Rank1", "value"]),
                         "trich_dan": "metrics/ket_qua_chuan.csv"})
    bang = pd.DataFrame(dong)
    bang.to_csv(os.path.join(RA, "so_sanh_bai_goc.csv"), index=False, encoding="utf-8")

    chon = [("OSNet MSMT17 (nhóm)", XAM, "OSNet MSMT17 · nhóm · zero-shot"),
            ("OSNet-AIN đa nguồn (nhóm)", XANH, "OSNet-AIN · nhóm · zero-shot"),
            ("Swin", "#f2b8a0", "Swin · tác giả · có huấn luyện (thấp nhất)"),
            ("BoT (R50)", "#ef8f66", "BoT ResNet-50 · tác giả · có huấn luyện"),
            ("V2E (ViT) - tác giả", CAM, "V2E · mô hình của tác giả")]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(4)
    w = 0.16
    for j, (mh, mau, nhan) in enumerate(chon):
        v = [bang[(bang.mo_hinh == mh) & (bang.chieu == c)].Rank1.iloc[0] for c in CHIEU]
        xs = x + (j - 2) * w
        ax.bar(xs, v, w * 0.92, color=mau, label=nhan)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 1, f"{vi:.1f}".replace(".", ","), ha="center", fontsize=10.5,
                    color=MUC2)
    ax.set_xticks(x, [TEN[c] for c in CHIEU], fontsize=13)
    ax.set_ylabel("Rank-1 (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e1")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=11.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.17))
    fig.savefig(os.path.join(RA, "so_sanh_rank1.png"))
    print("  so_sanh_rank1.png, so_sanh_bai_goc.csv")


if __name__ == "__main__":
    main()
