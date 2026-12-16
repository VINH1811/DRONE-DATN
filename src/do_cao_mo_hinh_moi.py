# -*- coding: utf-8 -*-
"""Rank-1 theo độ cao bay (trường A của ảnh truy vấn hoặc danh tính) cho các mô hình VN-03b,
tính từ kết quả từng truy vấn đã lưu (predictions/VN03b-tong/theo_query.npz).
Ghi ra metrics/VN03b-do-cao.csv.

Chạy từ gốc repo:  python src/do_cao_mo_hinh_moi.py
"""
from __future__ import annotations

import csv
import io
import os
import re

import numpy as np

PROT = ["exp1_aerial_to_cctv", "exp2_aerial_to_wearable", "exp4_cctv_to_aerial",
        "exp5_wearable_to_aerial"]
CAU = ["ain_imagenet|khong_flip|thuong", "ghep_3|flip|thuong"]
MUC = {"0": "thấp", "1": "vừa", "2": "cao"}


def qlist(p):
    q = []
    for d in io.open(os.path.join(os.environ.get("AGREID", "D:/Data/AG-ReID.v2"), p + ".txt"), encoding="utf-8"):
        d = d.strip().replace(chr(92), "/")
        if d.startswith("query/"):
            q.append(d)
    return q


def main():
    z = np.load("predictions/VN03b-tong/theo_query.npz")
    rng = np.random.default_rng(0)
    hang = []
    for cau in CAU:
        for p in PROT:
            r1 = z[f"{p}||{cau}||r1"]
            a = np.array([re.search(r"A(\d)C", os.path.basename(x)).group(1) for x in qlist(p)])
            assert len(a) == len(r1)
            for k in "012":
                v = r1[a == k]
                bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
                hang.append({"cau_hinh": cau, "protocol": p, "do_cao": MUC[k], "n": len(v),
                             "rank1": round(v.mean() * 100, 2),
                             "ci95_duoi": round(np.percentile(bs, 2.5) * 100, 2),
                             "ci95_tren": round(np.percentile(bs, 97.5) * 100, 2)})
                print(cau, p, MUC[k], hang[-1]["rank1"], hang[-1]["ci95_duoi"], hang[-1]["ci95_tren"], len(v))
    with io.open("metrics/VN03b-do-cao.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hang[0].keys()))
        w.writeheader()
        w.writerows(hang)


if __name__ == "__main__":
    main()
