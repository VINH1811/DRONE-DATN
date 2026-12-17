# -*- coding: utf-8 -*-
"""VN-03b: đánh giá các mô hình đã huấn luyện và các cách nâng cấp lúc suy luận, trên đúng
protocol AG-ReID.v2 của VN-03 (dùng lại hàm đọc protocol, đọc ảnh và chấm điểm của
eval_agreid.py, không viết lại).

Nâng cấp được thử, mỗi cái tách riêng để biết cái nào có ích:
  flip     : lấy trung bình đặc trưng của ảnh và ảnh lật ngang
  ghep     : nối đặc trưng của nhiều mô hình (mỗi cái chuẩn hoá L2 trước)
  rerank   : xếp hạng lại k-reciprocal (Zhong et al. 2017), k1 = 20, k2 = 6, lambda = 0,3
  cung_buoi: chỉ giữ ứng viên cùng buổi quay (mã T) — dùng thêm thông tin thời gian mà bài
             gốc KHÔNG dùng, nên báo cáo tách riêng. Tính trên TOÀN BỘ thứ hạng (VN-04 chỉ
             có top-100 nên ra cận dưới).

Đặc trưng được lưu đệm ra file .npz để các tổ hợp sau không phải chạy lại GPU.

Chạy (môi trường nckh), ví dụ:
  python src/eval_nang_cap.py --goc D:/Data/AG-ReID.v2/AG-ReID.v2 \
     --protocol-dir D:/Data/AG-ReID.v2 --ra predictions/VN03b \
     --mo-hinh ain_imagenet=osnet_ain_x1_0:checkpoints/VN03b-ain-imagenet/model.pth \
     --mo-hinh ain_tiep=osnet_ain_x1_0:checkpoints/VN03b-ain-tiep/model.pth \
     --mo-hinh bot_r50=bot_r50:checkpoints/VN03b-bot-r50/model.pth \
     --ghep ghep_3=ain_imagenet+ain_tiep+bot_r50 --rerank

Mỗi lần chạy ghi thêm cau_hinh_chay.json (lệnh, checkpoint, thành phần từng bộ ghép) và cột
thanh_phan trong ket_qua_nang_cap.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_agreid import (TapAnh, bootstrap, doc_protocol, nap_trong_so,  # noqa: E402
                         tinh_chi_so)

PROT = ["exp1_aerial_to_cctv", "exp2_aerial_to_wearable", "exp4_cctv_to_aerial",
        "exp5_wearable_to_aerial"]


def buoi(duong_dan):
    """Mã buổi T (ngày + sáng/chiều) từ tên ảnh."""
    import re
    return re.search(r"T(\d+)A", os.path.basename(duong_dan)).group(1)


def dung_mo_hinh(ten_model, ckpt, thiet_bi):
    from torchreid.reid import models
    if ten_model == "bot_r50":
        from train_agreid import BoTR50
        m = BoTR50(1000, pretrained=False)
    else:
        m = models.build_model(ten_model, num_classes=1000, loss="softmax", pretrained=False)
    if ten_model.startswith("resnet"):
        # BoT: bước cuối = 1, phải khớp với lúc huấn luyện
        m.layer4[0].conv2.stride = (1, 1)
        m.layer4[0].downsample[0].stride = (1, 1)
    sha = nap_trong_so(m, ckpt)
    return m.to(thiet_bi).eval(), sha


@torch.no_grad()
def trich(model, tap, thiet_bi, lo, flip):
    dl = DataLoader(tap, batch_size=lo, shuffle=False, num_workers=2)
    ds = []
    for x, _, _ in dl:
        x = x.to(thiet_bi)
        with torch.autocast("cuda", dtype=torch.float16, enabled=thiet_bi == "cuda"):
            f = model(x).float()
            if flip:
                f = f + model(torch.flip(x, dims=[3])).float()
        ds.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(ds).numpy()


_SHA = {}


def sha_tep(duong_dan):
    """SHA256 của checkpoint, tính một lần cho mỗi file."""
    if duong_dan not in _SHA:
        import hashlib
        h = hashlib.sha256()
        with open(duong_dan, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        _SHA[duong_dan] = h.hexdigest()
    return _SHA[duong_dan]


def dac_trung(ten, ten_model, ckpt, goc, pfile, ra, thiet_bi, lo, flip, cache_mh):
    """Đặc trưng query, gallery của một mô hình trên một protocol, có lưu đệm.

    File đệm lưu kèm SHA256 của checkpoint. Nếu checkpoint đã đổi (ví dụ huấn luyện lại với
    seed khác nhưng giữ tên), đặc trưng được tính lại thay vì lặng lẽ dùng bản cũ.
    """
    p = os.path.splitext(os.path.basename(pfile))[0]
    f = os.path.join(ra, "dac_trung", f"{ten}_{p}_{'flip' if flip else 'thuong'}.npz")
    sha = sha_tep(ckpt)
    if os.path.exists(f):
        z = np.load(f)
        if "sha256" not in z.files:
            print(f"  CẢNH BÁO: {os.path.basename(f)} không ghi SHA checkpoint (bản đệm cũ). "
                  f"Xoá thư mục dac_trung/ nếu đã đổi checkpoint.", flush=True)
            return z["qf"].astype(np.float32), z["gf"].astype(np.float32)
        if str(z["sha256"]) == sha:
            return z["qf"].astype(np.float32), z["gf"].astype(np.float32)
        print(f"  {os.path.basename(f)}: checkpoint đã đổi, tính lại đặc trưng", flush=True)
    if ten not in cache_mh:
        cache_mh[ten] = dung_mo_hinh(ten_model, ckpt, thiet_bi)
    q_ds, g_ds = doc_protocol(pfile)
    qf = trich(cache_mh[ten][0], TapAnh(goc, q_ds, False), thiet_bi, lo, flip)
    gf = trich(cache_mh[ten][0], TapAnh(goc, g_ds, False), thiet_bi, lo, flip)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    qf, gf = qf.astype(np.float16), gf.astype(np.float16)
    np.savez_compressed(f, qf=qf, gf=gf, sha256=np.array(sha))
    # trả về đúng bản đã lưu (fp16) để lần chạy đầu và các lần dùng đệm cho cùng kết quả
    return qf.astype(np.float32), gf.astype(np.float32)


def nhan(goc, pfile):
    from eval_agreid import doc_nhan
    q_ds, g_ds = doc_protocol(pfile)
    qp, qc = zip(*[doc_nhan(x, False) for x in q_ds])
    gp, gc = zip(*[doc_nhan(x, False) for x in g_ds])
    return (np.array(qp), np.array(qc), np.array(gp), np.array(gc),
            np.array([buoi(x) for x in q_ds]), np.array([buoi(x) for x in g_ds]))


def rerank(qf, gf):
    from torchreid.reid.utils.rerank import re_ranking
    qg = 2 - 2 * (qf @ gf.T)
    qq = 2 - 2 * (qf @ qf.T)
    gg = 2 - 2 * (gf @ gf.T)
    return re_ranking(qg.astype(np.float32), qq.astype(np.float32), gg.astype(np.float32))


def cham(dist, qp, qc, gp, gc, lan_bs):
    thu_tu = np.argsort(dist, axis=1)
    cmc, ap, _ = tinh_chi_so(thu_tu, qp, qc, gp, gc)
    r1lo, r1hi = bootstrap(cmc[:, 0], lan_bs)
    mlo, mhi = bootstrap(ap, lan_bs)
    return {"rank1": cmc[:, 0].mean() * 100, "rank5": cmc[:, 4].mean() * 100,
            "rank10": cmc[:, 9].mean() * 100, "mAP": ap.mean() * 100,
            "rank1_ci95_duoi": r1lo * 100, "rank1_ci95_tren": r1hi * 100,
            "mAP_ci95_duoi": mlo * 100, "mAP_ci95_tren": mhi * 100}, cmc[:, 0], ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True)
    ap.add_argument("--protocol-dir", required=True)
    ap.add_argument("--ra", required=True)
    ap.add_argument("--mo-hinh", action="append", required=True,
                    help="ten=model_torchreid:duong_dan_ckpt (lặp lại được)")
    ap.add_argument("--ghep", action="append", default=[],
                    help="tên tổ hợp=ten1+ten2 (nối đặc trưng)")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--lo", type=int, default=128)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.ra, exist_ok=True)

    mh = {}
    for s in a.mo_hinh:
        ten, rest = s.split("=", 1)
        ten_model, ckpt = rest.split(":", 1)
        mh[ten] = (ten_model, ckpt)
    # Thành phần từng bộ ghép: kiểm tra tên và ghi lại, để kết quả luôn truy được nguồn
    thanh_phan = {ten: [ten]
                  for ten in mh}
    for g in a.ghep:
        ten, ds = g.split("=", 1)
        ds = ds.split("+")
        thieu = [t for t in ds if t not in mh]
        if thieu:
            raise SystemExit(f"--ghep {g}: không có mô hình {thieu} trong --mo-hinh")
        thanh_phan[ten] = ds
    with io.open(os.path.join(a.ra, "cau_hinh_chay.json"), "w", encoding="utf-8") as f:
        json.dump({"lenh": sys.argv, "mo_hinh": {k: {"kien_truc": v[0], "checkpoint": v[1]}
                                                  for k, v in mh.items()},
                   "ghep": thanh_phan, "rerank": a.rerank, "bootstrap": a.bootstrap},
                  f, ensure_ascii=False, indent=1)
    for ten, ds in thanh_phan.items():
        print(f"  {ten:16s} = {' + '.join(ds)}", flush=True)
    cache_mh, hang, theo_q = {}, [], {}

    for p in PROT:
        pfile = os.path.join(a.protocol_dir, p + ".txt")
        qp, qc, gp, gc, qb, gb = nhan(a.goc, pfile)
        print(f"\n=== {p}: {len(qp)} query, {len(gp)} gallery ===", flush=True)
        dt = {}
        for ten, (tm, ck) in mh.items():
            for flip in (False, True):
                dt[(ten, flip)] = dac_trung(ten, tm, ck, a.goc, pfile, a.ra, thiet_bi, a.lo,
                                            flip, cache_mh)
        for g in a.ghep:
            ten, ds = g.split("=", 1)
            for flip in (False, True):
                ph = [dt[(t, flip)] for t in ds.split("+")]
                qf = np.concatenate([x[0] for x in ph], 1) / np.sqrt(len(ph))
                gf = np.concatenate([x[1] for x in ph], 1) / np.sqrt(len(ph))
                dt[(ten, flip)] = (qf, gf)

        cung = (qb[:, None] == gb[None, :])
        for (ten, flip), (qf, gf) in dt.items():
            qf, gf = qf.astype(np.float32), gf.astype(np.float32)
            dist = 2 - 2 * (qf @ gf.T)
            dk = [("thuong", dist)]
            if a.rerank and flip:
                print(f"  rerank {ten}...", flush=True)
                dk.append(("rerank", rerank(qf, gf)))
            for ten_dk, d in dk:
                for loc in ("", "+cung_buoi"):
                    dd = d if not loc else np.where(cung, d, d.max() + 1)
                    kq, r1, apq = cham(dd, qp, qc, gp, gc, a.bootstrap)
                    cau = f"{ten}|{'flip' if flip else 'khong_flip'}|{ten_dk}{loc}"
                    hang.append({"protocol": p, "cau_hinh": cau, "mo_hinh": ten,
                                 "thanh_phan": "+".join(thanh_phan[ten]),
                                 "flip": flip, "xep_lai": ten_dk, "cung_buoi": bool(loc),
                                 "n_query": len(qp), **{k: round(v, 2) for k, v in kq.items()}})
                    theo_q[(p, cau)] = (r1, apq)
                    print(f"  {cau:45s} R1 {kq['rank1']:6.2f}  mAP {kq['mAP']:6.2f}", flush=True)

    with io.open(os.path.join(a.ra, "ket_qua_nang_cap.csv"), "w", encoding="utf-8-sig",
                 newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hang[0].keys()))
        w.writeheader()
        w.writerows(hang)
    np.savez_compressed(os.path.join(a.ra, "theo_query.npz"),
                        **{f"{p}||{c}||r1": v[0] for (p, c), v in theo_q.items()},
                        **{f"{p}||{c}||ap": v[1] for (p, c), v in theo_q.items()})
    print(f"\nĐã ghi {a.ra}/ket_qua_nang_cap.csv", flush=True)


if __name__ == "__main__":
    main()
