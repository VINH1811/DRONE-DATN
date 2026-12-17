# -*- coding: utf-8 -*-
"""Sơ đồ hệ thống ba đề tài con cho báo cáo phương pháp ĐT2.

Chạy:  python src/hinh_phuong_phap.py   ->  reports/hinh_phuong_phap/so_do_he_thong.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import FancyBboxPatch        # noqa: E402

plt.rcParams["font.family"] = "Times New Roman"
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RA = os.path.join(GOC, "reports", "hinh_phuong_phap")
XAM, XANH, NGOC, CAM, MUC = "#9a9993", "#2a78d6", "#1baf7a", "#eb6834", "#0b0b0b"


def hop(ax, x, y, w, h, mau, tieu_de, noi_dung, dam=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=mau if dam else "white", ec=mau, lw=2.2))
    c = "white" if dam else MUC
    ax.text(x + w / 2, y + h - 0.32, tieu_de, ha="center", va="top", fontsize=15,
            fontweight="bold", color=c if dam else mau)
    ax.text(x + w / 2, y + h / 2 - 0.25, noi_dung, ha="center", va="center", fontsize=12.5,
            color=c, linespacing=1.4)


def mui_ten(ax, x1, y1, x2, y2, nhan=""):
    ax.annotate("", (x2, y2), (x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=2, color="#52514e", mutation_scale=18))
    if nhan:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.22, nhan, ha="center", va="bottom",
                fontsize=11.5, color="#52514e", style="italic")


def main():
    os.makedirs(RA, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 4.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0.2, 5.1)
    ax.axis("off")
    hop(ax, 0.1, 2.6, 2.4, 2.4, XAM, "Người dùng",
        "mô tả người cần tìm\nbằng lời nói tiếng Việt")
    hop(ax, 3.8, 2.6, 2.6, 2.4, NGOC, "ĐT3 — Tìm người",
        "tìm trong ảnh camera\nmặt đất theo mô tả")
    hop(ax, 7.7, 2.6, 3.0, 2.4, XANH, "ĐT2 — Bàn giao",
        "CH1 định vị trên mặt đất\nCH2 nhận lại từ drone\nCH3 giao hay từ chối", dam=True)
    hop(ax, 12.0, 2.6, 2.6, 2.4, CAM, "ĐT1 — Bám theo",
        "drone bay tới\nvà bám theo người")
    mui_ten(ax, 2.6, 3.8, 3.7, 3.8, "câu mô tả")
    mui_ten(ax, 6.5, 3.8, 7.6, 3.8, "ảnh người")
    mui_ten(ax, 10.8, 3.8, 11.9, 3.8, "mục tiêu")
    ax.text(9.2, 2.25, "Nếu không chắc đúng người: TỪ CHỐI bàn giao,\n"
            "để drone không bám nhầm", ha="center", va="top", fontsize=12.5, color=XANH)
    ax.text(7.5, 0.55, "Không dùng nhận diện khuôn mặt — chỉ dùng ngoại hình toàn thân "
            "(quần áo, dáng người)", ha="center", fontsize=12, color="#52514e")
    fig.savefig(os.path.join(RA, "so_do_he_thong.png"), dpi=150, bbox_inches="tight",
                facecolor="white")
    print("Đã ghi", os.path.join(RA, "so_do_he_thong.png"))


if __name__ == "__main__":
    main()
