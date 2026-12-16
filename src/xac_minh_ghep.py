# -*- coding: utf-8 -*-
"""Xác minh thành phần một bộ ghép mô hình từ đặc trưng đã lưu, không cần GPU.

Lần chạy VN03b-tong (16/10/2026) chỉ ghi nhãn bộ ghép (ghep_3, ghep_2osnet, ghep_bot_osnet)
mà không ghi thành phần. Script này thử mọi cách chọn k mô hình trong các đặc trưng đã lưu ở
<ra>/dac_trung/, ghép đúng như eval_nang_cap.py, chấm bằng đúng hàm của eval_agreid.py, rồi so
với ket_qua_nang_cap.csv. Tổ hợp nào khớp đến 0,01 điểm là thành phần thật.

Chạy:
  python src/xac_minh_ghep.py --goc <AG-ReID.v2>/AG-ReID.v2 --protocol-dir <AG-ReID.v2> \
      --ra predictions/VN03b-tong --bo-ghep ghep_3 --k 3
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_agreid import tinh_chi_so  # noqa: E402
from eval_nang_cap import PROT, nhan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True)
    ap.add_argument("--protocol-dir", required=True)
    ap.add_argument("--ra", required=True, help="thư mục có dac_trung/ và ket_qua_nang_cap.csv")
    ap.add_argument("--bo-ghep", required=True, help="nhãn bộ ghép trong CSV, ví dụ ghep_3")
    ap.add_argument("--k", type=int, required=True, help="số mô hình trong bộ ghép")
    ap.add_argument("--khong-flip", action="store_true", help="dùng đặc trưng không lật")
    a = ap.parse_args()

    thu_muc = os.path.join(a.ra, "dac_trung")
    a.flip = not a.khong_flip
    duoi = "_flip.npz" if a.flip else "_thuong.npz"
    ten_mh = sorted({f.split("_exp")[0] for f in os.listdir(thu_muc) if f.endswith(duoi)})
    cau = f"{a.bo_ghep}|{'flip' if a.flip else 'khong_flip'}|thuong"
    goc = {r["protocol"]: (float(r["rank1"]), float(r["mAP"]))
           for r in csv.DictReader(io.open(os.path.join(a.ra, "ket_qua_nang_cap.csv"),
                                           encoding="utf-8-sig")) if r["cau_hinh"] == cau}
    print(f"Mô hình có đặc trưng: {ten_mh}\nSo với dòng '{cau}' trong CSV\n")

    khop = {}
    for p in PROT:
        qp, qc, gp, gc, _, _ = nhan(a.goc, os.path.join(a.protocol_dir, p + ".txt"))
        for to_hop in itertools.combinations(ten_mh, a.k):
            ph = [np.load(os.path.join(thu_muc, f"{t}_{p}{duoi[:-4]}.npz")) for t in to_hop]
            qf = np.concatenate([x["qf"] for x in ph], 1).astype(np.float32) / np.sqrt(a.k)
            gf = np.concatenate([x["gf"] for x in ph], 1).astype(np.float32) / np.sqrt(a.k)
            cmc, ap_q, _ = tinh_chi_so(np.argsort(2 - 2 * (qf @ gf.T), 1), qp, qc, gp, gc)
            r1, m = cmc[:, 0].mean() * 100, ap_q.mean() * 100
            dung = abs(r1 - goc[p][0]) < 0.01 and abs(m - goc[p][1]) < 0.01
            khop.setdefault(to_hop, []).append(dung)
            print(f"  {p:26s} {' + '.join(to_hop):45s} R1 {r1:6.2f}  mAP {m:6.2f}"
                  f"{'   <- khớp CSV' if dung else ''}")
    ket = [t for t, v in khop.items() if all(v)]
    print(f"\n{a.bo_ghep} = {' + '.join(ket[0]) if len(ket) == 1 else ket}")


if __name__ == "__main__":
    main()
