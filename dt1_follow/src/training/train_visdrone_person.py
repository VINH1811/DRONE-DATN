#!/usr/bin/env python3
"""Script CLI huấn luyện tinh chỉnh YOLO11s 2 lớp người trên VisDrone2019-DET."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11s 2 lớp người trên VisDrone")
    parser.add_argument("--data-yaml", required=True, help="Đường dẫn visdrone_person.yaml")
    parser.add_argument("--train-cfg", default="configs/visdrone_person_train.yaml")
    parser.add_argument("--project", default="runs/visdrone_person")
    parser.add_argument("--name", default="yolo11s_1280_2cls")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.train_cfg)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg["train"]

    model = YOLO(cfg["model"])
    results = model.train(
        data=args.data_yaml,
        epochs=args.epochs or int(tcfg["epochs"]),
        patience=int(tcfg["patience"]),
        imgsz=args.imgsz or int(tcfg["imgsz"]),
        batch=args.batch or int(tcfg["batch"]),
        workers=int(tcfg["workers"]),
        optimizer=tcfg["optimizer"],
        lr0=float(tcfg["lr0"]),
        lrf=float(tcfg["lrf"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_epochs=float(tcfg["warmup_epochs"]),
        cos_lr=bool(tcfg["cos_lr"]),
        amp=bool(tcfg["amp"]),
        close_mosaic=int(tcfg["close_mosaic"]),
        mosaic=float(tcfg["mosaic"]),
        scale=float(tcfg["scale"]),
        fliplr=float(tcfg["fliplr"]),
        hsv_h=float(tcfg["hsv_h"]),
        hsv_s=float(tcfg["hsv_s"]),
        hsv_v=float(tcfg["hsv_v"]),
        seed=int(tcfg["seed"]),
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
    )

    best_pt = Path(results.save_dir) / "weights/best.pt"
    if best_pt.exists():
        dst_pt = ROOT / "weights/detectors/yolo11s_visdrone_person_best.pt"
        dst_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dst_pt)
        digest = sha256_file(dst_pt)
        manifest = {"weights": str(dst_pt), "sha256": digest, "save_dir": str(results.save_dir)}
        (Path(results.save_dir) / "train_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Đã xuất {dst_pt} (SHA256={digest})")


if __name__ == "__main__":
    main()
