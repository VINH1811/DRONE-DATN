# -*- coding: utf-8 -*-
"""VN-03b: huấn luyện mô hình nhận lại người trên tập train của AG-ReID.v2, để có kết quả
"có huấn luyện" so được với Bảng VI của bài gốc (Nguyen et al., IEEE TIFS 2024).

Tác giả chỉ công bố mã đọc dữ liệu (agreidtools), không công bố mã huấn luyện. Cấu hình
ở đây dựng lại theo mô tả trong bài và theo khung BoT (Luo et al. 2019) mà bài dùng làm
mô hình cơ sở:
  - danh tính = bộ ba P + T + A, đúng như agreidtools/datasets/agreidv2.py
  - ảnh 256 × 128, lật ngang, đệm 10 rồi cắt ngẫu nhiên, xoá ngẫu nhiên (p = 0,5)
  - lô 16 danh tính × 4 ảnh, cross-entropy làm mịn nhãn 0,1 + triplet lề 0,3 (batch-hard)
  - Adam, khởi động tuyến tính rồi giảm cosin, độ chính xác hỗn hợp (AMP)
Tập test (query/, gallery/) KHÔNG được đọc ở đây; đánh giá bằng eval_agreid.py như VN-03.

Chạy (môi trường nckh):
  python src/train_agreid.py --goc D:/Data/AG-ReID.v2/AG-ReID.v2 \
      --model osnet_ain_x1_0 --init imagenet --ra checkpoints/VN03b-ain-imagenet
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T

from torchreid.reid import models
from torchreid.reid.losses import CrossEntropyLoss, TripletLoss

MAU = re.compile(r"P(\d+)T(\d+)A(\d+)C(\d+)F(\d+)")


class BoTR50(torch.nn.Module):
    """BoT (Luo et al. 2019): ResNet-50 bước cuối 1 + BNNeck.
    Triplet tính trên đặc trưng trước BN, phân loại trên đặc trưng sau BN; khi suy luận trả
    đặc trưng sau BN. Không có BNNeck, CE và triplet kéo ngược nhau và mô hình sụp (đã gặp:
    độ chính xác train đứng yên 2% suốt 7 epoch)."""

    def __init__(self, so_lop: int, pretrained: bool):
        super().__init__()
        base = models.build_model("resnet50", num_classes=so_lop, loss="triplet",
                                  pretrained=pretrained)
        base.layer4[0].conv2.stride = (1, 1)
        base.layer4[0].downsample[0].stride = (1, 1)
        self.base = base
        self.bn = torch.nn.BatchNorm1d(2048)
        self.bn.bias.requires_grad_(False)
        self.cls = torch.nn.Linear(2048, so_lop, bias=False)
        torch.nn.init.normal_(self.cls.weight, std=0.001)

    def forward(self, x):
        b = self.base
        f = b.featuremaps(x)
        ft = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        fi = self.bn(ft)
        if not self.training:
            return fi
        return self.cls(fi), ft


class TapTrain(Dataset):
    def __init__(self, goc: str, tf):
        self.ds = sorted(glob.glob(os.path.join(goc, "train_all", "*", "*.jpg")))
        pids = sorted({"".join(MAU.search(os.path.basename(f)).groups()[:3]) for f in self.ds})
        self.nhan = {p: i for i, p in enumerate(pids)}
        self.pid = [self.nhan["".join(MAU.search(os.path.basename(f)).groups()[:3])]
                    for f in self.ds]
        self.tf = tf

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.tf(Image.open(self.ds[i]).convert("RGB")), self.pid[i]


class LayTheoNguoi(Sampler):
    """Mỗi lô P danh tính × K ảnh (RandomIdentitySampler của BoT)."""

    def __init__(self, pids, p=16, k=4, seed=0):
        self.k, self.p = k, p
        self.theo = defaultdict(list)
        for i, pid in enumerate(pids):
            self.theo[pid].append(i)
        self.rng = random.Random(seed)

    def __iter__(self):
        khoi = []
        for idx in self.theo.values():
            idx = list(idx)
            if len(idx) < self.k:
                idx = idx + self.rng.choices(idx, k=self.k - len(idx))
            self.rng.shuffle(idx)
            for s in range(0, len(idx) - self.k + 1, self.k):
                khoi.append(idx[s:s + self.k])
        self.rng.shuffle(khoi)
        # Gom các khối K ảnh đã xáo trộn thành lô P × K. Khác RandomIdentitySampler của BoT:
        # KHÔNG bảo đảm P danh tính khác nhau trong một lô (ước tính khoảng 15% số lô có một
        # danh tính lặp lại). Giữ nguyên để tái lập đúng các checkpoint VN03b đã báo cáo.
        lo, dang = [], []
        for b in khoi:
            dang.extend(b)
            if len(dang) == self.p * self.k:
                lo.extend(dang)
                dang = []
        return iter(lo)

    def __len__(self):
        n = sum(len(v) // self.k for v in self.theo.values())
        return (n // self.p) * self.p * self.k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True)
    ap.add_argument("--model", default="osnet_ain_x1_0")
    ap.add_argument("--init", default="imagenet",
                    help="'imagenet' hoặc đường dẫn checkpoint ReID để huấn luyện tiếp")
    ap.add_argument("--ra", required=True)
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--khoi-dong", type=int, default=5, help="số epoch khởi động lr")
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261016)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    os.makedirs(a.ra, exist_ok=True)

    tf = T.Compose([T.Resize((256, 128)), T.RandomHorizontalFlip(), T.Pad(10),
                    T.RandomCrop((256, 128)), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                    T.RandomErasing(p=0.5, value=(0.4914, 0.4822, 0.4465))])
    tap = TapTrain(a.goc, tf)
    so_nguoi = len(tap.nhan)
    print(f"Tập train: {len(tap)} ảnh, {so_nguoi} danh tính (P+T+A)", flush=True)
    dl = DataLoader(tap, batch_size=a.p * a.k, sampler=LayTheoNguoi(tap.pid, a.p, a.k, a.seed),
                    num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)

    if a.model == "bot_r50":
        model = BoTR50(so_nguoi, pretrained=(a.init == "imagenet"))
    else:
        model = models.build_model(a.model, num_classes=so_nguoi, loss="triplet",
                                   pretrained=(a.init == "imagenet"))
    if a.model.startswith("resnet"):
        # BoT: bước cuối = 1 để giữ bản đồ đặc trưng 16 × 8 thay vì 8 × 4
        model.layer4[0].conv2.stride = (1, 1)
        model.layer4[0].downsample[0].stride = (1, 1)
    if a.init != "imagenet":
        o = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = o.get("state_dict", o)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        goc = model.state_dict()
        dung = {k: v for k, v in sd.items() if k in goc and goc[k].shape == v.shape}
        model.load_state_dict(dung, strict=False)
        print(f"Khởi tạo từ {a.init}: nạp {len(dung)}/{len(goc)} tensor", flush=True)
    model = model.cuda()

    ce = CrossEntropyLoss(num_classes=so_nguoi, use_gpu=True, label_smooth=True)
    tri = TripletLoss(margin=0.3)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=5e-4)
    so_buoc = len(dl) * a.epoch
    kd = len(dl) * a.khoi_dong

    def lr_tai(b):
        if b < kd:
            return a.lr * (0.1 + 0.9 * b / kd)
        return a.lr * 0.5 * (1 + math.cos(math.pi * (b - kd) / max(1, so_buoc - kd)))

    scaler = torch.amp.GradScaler("cuda")
    nhat_ky, buoc, t0 = [], 0, time.time()
    for ep in range(a.epoch):
        model.train()
        tong, dung_lo, dem = 0.0, 0, 0
        for x, y in dl:
            for g in opt.param_groups:
                g["lr"] = lr_tai(buoc)
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, feat = model(x)
                loss = ce(logits.float(), y) + tri(feat.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tong += loss.item()
            dung_lo += (logits.argmax(1) == y).float().mean().item()
            dem += 1
            buoc += 1
        dong = {"epoch": ep + 1, "loss": tong / dem, "acc_train": dung_lo / dem,
                "lr": lr_tai(buoc - 1), "phut": (time.time() - t0) / 60}
        nhat_ky.append(dong)
        print(json.dumps(dong), flush=True)
        if (ep + 1) % 10 == 0 or ep + 1 == a.epoch:
            torch.save({"state_dict": model.state_dict(), "epoch": ep + 1},
                       os.path.join(a.ra, "model.pth"))
    with open(os.path.join(a.ra, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"cau_hinh": vars(a), "so_anh": len(tap), "so_danh_tinh": so_nguoi,
                   "nhat_ky": nhat_ky}, f, ensure_ascii=False, indent=1)
    print("Xong:", os.path.join(a.ra, "model.pth"), flush=True)


if __name__ == "__main__":
    main()
