# Dữ liệu

Kho này **không chứa ảnh**. Hãy tải AG-ReID.v2 từ repo chính thức của tác giả:
[huynguyen792/AG-ReID.v2](https://github.com/huynguyen792/AG-ReID.v2).

```bash
python -m gdown --folder "https://drive.google.com/drive/folders/16r7G_CuUqfWG6_UCT7goIGRMqJird6vK" -O <AG>
cd <AG> && python -c "import zipfile; zipfile.ZipFile('AG-ReID.v2.zip').extractall('.')"
```

Sau khi giải nén:

```text
<AG>/
├── AG-ReID.v2/{train_all, query, gallery}/   # dùng cho --goc
├── exp1_aerial_to_cctv.txt                  # 4 protocol của tác giả, dùng cho --protocol-dir
├── exp2_aerial_to_wearable.txt
├── exp4_cctv_to_aerial.txt
├── exp5_wearable_to_aerial.txt
└── qut_attribute_v8.mat                     # nhãn thuộc tính (VN-07/08 dùng)
```

| Protocol | Chiều | Query | Gallery |
|---|---|---:|---:|
| `exp1_aerial_to_cctv` | UAV → CCTV | 2.356 | 6.347 |
| `exp2_aerial_to_wearable` | UAV → kính đeo | 2.209 | 12.912 |
| `exp4_cctv_to_aerial` | CCTV → UAV | 1.811 | 14.362 |
| `exp5_wearable_to_aerial` | Kính đeo → UAV | 2.340 | 12.568 |

**Lưu ý:** danh tính là bộ ba người + thời điểm + độ cao (`pid = int(P + T + A)`), đúng như mã của
tác giả. Không sửa quy ước này, nếu không sẽ không so được với bài gốc.

Trọng số khởi tạo `osnet_ain_x1_0_dangguon_msdc.pth` (dùng cho mốc zero-shot và mô hình học tiếp)
lấy từ Model Zoo của [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md),
đặt vào `models/`. Kiểm tra bằng `checkpoints/SHA256SUMS`.
