---
title: "BÁO CÁO PHƯƠNG PHÁP — ĐỀ TÀI CON 2: BÀN GIAO MỤC TIÊU TỪ CAMERA MẶT ĐẤT SANG DRONE"
---

**Đề tài NCKH cấp Trường 2026–2027:** *Nghiên cứu và phát triển drone có khả năng theo dõi người
thông qua mô tả bằng lời nói* · **Người thực hiện:** Nguyễn Văn Vinh · **Chủ nhiệm:** ThS. Lê Thị
Thùy Trang · Trường Đại học Đại Nam

# 1. Bài toán

Camera giám sát mặt đất phát hiện người cần tìm, rồi **giao người đó cho drone** để drone bay tới
và bám theo. ĐT2 phụ trách khâu giao nhận, gồm ba câu hỏi:

| Câu hỏi | Nội dung | Cách nghiên cứu hiện tại |
|---|---|---|
| **CH1 — Định vị** | Người ở pixel nào trên camera thì đứng ở đâu trên mặt đất, sai bao nhiêu mét? | Mô phỏng homography (VN-06) và đo độ trôi máy quay |
| **CH2 — Nhận lại** | Nhìn từ trên cao, drone có nhận ra đúng người camera mặt đất đã thấy không? | Đánh giá trên bộ chuẩn AG-ReID.v2 (VN-03, VN-03b, VN-04) |
| **CH3 — Bàn giao** | Khi nào được phép giao, khi nào phải từ chối để drone không bám nhầm? | Chọn ngưỡng trên phiên 1, kiểm tra trên phiên 2 (VN-07, VN-08) |

**Phạm vi.** Mọi kết quả dưới đây là trên **bộ dữ liệu công khai AG-ReID.v2** hoặc **mô phỏng**.
Pilot thực địa tại trường đã được duyệt nhưng chưa quay. Hệ thống **không dùng nhận diện khuôn mặt**
hay đặc trưng sinh trắc.

# 2. Dữ liệu

**AG-ReID.v2** (Nguyen et al., IEEE TIFS 2024) gồm 100.502 ảnh của 1.615 danh tính, quay bằng ba
loại thiết bị: UAV (15–45 m), CCTV (khoảng 3 m) và kính đeo (khoảng 1,5 m). Mỗi danh tính là bộ ba
người + thời điểm + độ cao, đúng như mã của tác giả.

| Phần | Nội dung |
|---|---|
| Train | 807 danh tính, 51.530 ảnh |
| Test | 4 protocol của tác giả, giữ nguyên không chỉnh |

| Protocol | Chiều | Query | Gallery |
|---|---|---:|---:|
| `exp1_aerial_to_cctv` | UAV → CCTV | 2.356 | 6.347 |
| `exp2_aerial_to_wearable` | UAV → kính đeo | 2.209 | 12.912 |
| `exp4_cctv_to_aerial` | CCTV → UAV | 1.811 | 14.362 |
| `exp5_wearable_to_aerial` | Kính đeo → UAV | 2.340 | 12.568 |

Hai chiều CCTV → UAV và kính đeo → UAV đúng với tình huống bàn giao: ảnh mặt đất tìm trong ảnh drone.

# 3. Phương pháp nhận lại người (CH2)

## 3.1. Mốc ban đầu — VN-03

OSNet-AIN chưa huấn luyện trên AG-ReID.v2 (checkpoint khái quát miền, học trên MSMT17 + Duke +
CUHK03), so với OSNet thường học trên MSMT17.

## 3.2. Huấn luyện trên dữ liệu đích — VN-03b

Tác giả AG-ReID.v2 không công bố mã huấn luyện. Nhóm dựng lại theo khung **BoT** (Luo et al. 2019),
là mô hình cơ sở mà bài gốc dùng ([train_agreid.py](../src/train_agreid.py)).

| Thành phần | Thiết lập |
|---|---|
| Ảnh vào | 256 × 128 |
| Tăng cường | Lật ngang; đệm 10 px rồi cắt ngẫu nhiên; xoá ngẫu nhiên p = 0,5 |
| Lấy mẫu | Mỗi lô 16 danh tính × 4 ảnh |
| Hàm mất mát | Cross-entropy làm mịn nhãn 0,1 + triplet batch-hard, lề 0,3 |
| Tối ưu | Adam; khởi động tuyến tính rồi giảm cosin; AMP; seed 20261016 |
| Phần cứng | RTX 3060 Laptop 6 GB |

| Mô hình | Khởi tạo | Epoch | lr | Kích thước | Mã trong kết quả |
|---|---|---:|---:|---:|---|
| OSNet-AIN x1.0 | ImageNet | 40 | 3,5e-4 | 11 MB | `ain_imagenet` |
| OSNet-AIN x1.0 học tiếp | Checkpoint khái quát miền ở 3.1 | 20 | 1,5e-4 | 11 MB | `ain_tiep` |
| BoT ResNet-50 (last stride 1 + BNNeck) | ImageNet | 40 | 3,5e-4 | 103 MB | `bot_r50` |

**BNNeck là bắt buộc.** Thiếu lớp này, cross-entropy và triplet kéo ngược nhau: độ chính xác train
đứng yên ở 2% suốt 7 epoch. Thêm BNNeck thì mô hình học bình thường.

## 3.3. Suy luận và ghép mô hình

Thực hiện trong [eval_nang_cap.py](../src/eval_nang_cap.py):

1. **Lật ảnh:** cộng đặc trưng ảnh gốc và ảnh lật ngang, rồi chuẩn hoá L2.
2. **Ghép mô hình:** nối các vector đã chuẩn hoá rồi chia cho √(số mô hình). Kết quả là độ tương đồng
   cosin của bộ ghép bằng trung bình cosin của các mô hình thành phần.

   | Bộ ghép | Thành phần |
   |---|---|
   | `ghep_2osnet` | `ain_imagenet` + `ain_tiep` |
   | `ghep_bot_osnet` | `ain_imagenet` + `bot_r50` |
   | `ghep_3` | `ain_imagenet` + `ain_tiep` + `bot_r50` |

3. **Xếp hạng lại** (tuỳ chọn): k-reciprocal (Zhong et al. 2017), k1 = 20, k2 = 6, λ = 0,3.
4. **Lọc cùng buổi** (tuỳ chọn): chỉ giữ ứng viên cùng buổi quay với query. Cách này dùng thêm thông
   tin thời gian mà bài gốc không dùng, nên luôn báo cáo riêng.

## 3.4. Chấm điểm

- **Rank-1:** ảnh đúng đầu tiên đứng hạng 1. **mAP:** theo chuẩn Market-1501, loại ảnh trùng cả danh
  tính lẫn camera với query.
- **Khoảng tin cậy 95%:** bootstrap 1.000 lần trên tập query.
- **So hai cách làm:** so sánh cặp trên cùng từng query (quy ước C-03 của nhóm).
- **Trung bình 4 chiều:** trung bình cộng không trọng số.

# 4. Phương pháp bàn giao (CH3) — VN-07, VN-08

Thực hiện trong [vn07_vn08_ban_giao.py](../src/vn07_vn08_ban_giao.py), trên hai chiều CCTV → UAV và
kính đeo → UAV:

1. **Chia theo ngày quay:** những ngày sớm nhất làm phiên 1 cho đến khi đủ 50% số query; phần còn lại
   là phiên 2. Danh sách chia lưu trong `split_manifest_*.csv`.
2. **Hai điều kiện:** **A** — chỉ so ngoại hình; **B** — so ngoại hình và chỉ xét ứng viên cùng buổi.
3. **Mục tiêu vắng mặt:** xoá người đúng khỏi gallery để xem hệ thống có biết từ chối không.
4. **Người mặc giống:** đánh dấu các ca có người khác cùng áo, quần, túi và màu tóc (theo nhãn thuộc
   tính của bộ dữ liệu).
5. **Chọn ngưỡng τ trên phiên 1** sao cho tỉ lệ nhận nhầm khi mục tiêu vắng mặt không quá 10%. Khoá
   τ, rồi mới đánh giá trên phiên 2.
6. **Quy tắc:** điểm cao nhất ≥ τ thì bàn giao; ngược lại thì từ chối.

# 5. Phương pháp định vị (CH1) — VN-06

Thực hiện trong [vn06_mo_phong_dinh_vi.py](../src/vn06_mo_phong_dinh_vi.py): mô phỏng 2.000 lần
quy trình hiệu chuẩn homography bằng 4 điểm mốc, rồi đo sai số ở các điểm khác. Các nguồn sai được
thêm dần (điểm mốc, vị trí chân người, độ trôi máy quay) để xem nguồn nào lớn nhất. Thử hai cách đặt
máy: chân máy 2,5 m và tầng cao 15 m. Độ trôi máy quay **đo thật** trên video cũ của trường: 3 px sau
30 phút, 11,6 px sau 2 giờ (khung 640 px). Các tham số khác là **giả định**.

# 6. Kết quả chính

## 6.1. Nhận lại người (Rank-1 / mAP, %)

| Cấu hình | UAV→CCTV | UAV→kính | CCTV→UAV | Kính→UAV | **TB** |
|---|---|---|---|---|---|
| OSNet-AIN zero-shot (VN-03) | 33,8 / 22,2 | 26,5 / 15,6 | 27,9 / 19,5 | 20,1 / 13,4 | 27,1 / 17,7 |
| OSNet-AIN huấn luyện | 79,8 / 68,5 | 82,4 / 70,4 | 78,0 / 67,7 | 80,0 / 68,9 | 80,1 / 68,9 |
| BoT ResNet-50 | 81,6 / 72,3 | 86,3 / 75,2 | 82,4 / 72,2 | 82,6 / 72,3 | 83,2 / 73,0 |
| Ghép BoT + OSNet | — | — | — | — | 87,1 / 78,5 |
| **Ghép 3 + lật** | 88,0 / 79,8 | 89,6 / 82,0 | 86,6 / 79,4 | 86,7 / 79,5 | **87,7 / 80,2** |
| Ghép 3 + lật + xếp hạng lại | 87,5 / 87,1 | 88,0 / 87,8 | 86,5 / 86,8 | 84,3 / 85,3 | 86,6 / **86,8** |
| *Tác giả: BoT ResNet-50* | *80,7 / 71,5* | *86,1 / 76,0* | *79,5 / 69,7* | *82,7 / 72,4* | *82,2 / 72,4* |
| *Tác giả: V2E* | *88,8 / 80,7* | *93,6 / 84,8* | *87,9 / 78,5* | *88,6 / 80,1* | *89,7 / 81,0* |

**Nhận xét:**

- **Huấn luyện trên dữ liệu đích** là yếu tố lớn nhất: Rank-1 tăng từ 27,1% lên 80,1%.
- **Tái lập BoT đạt mức của tác giả:** 83,2% so với 82,2%; ở 3/4 chiều, số của tác giả nằm trong
  khoảng tin cậy của nhóm.
- **Ghép CNN lớn với CNN nhẹ khác kiến trúc** thêm khoảng +3,9 điểm. Mô hình OSNet thứ hai chỉ thêm
  +0,1, lật ảnh thêm +0,5.
- **Xếp hạng lại** tăng mAP +6,6 điểm nhưng giảm Rank-1 1,1 điểm.
- **Bộ ghép 3 mô hình vẫn thấp hơn V2E** (mô hình đơn dùng ViT) 0,7–4,0 điểm Rank-1.

## 6.2. Hai phát hiện thay đổi theo việc có huấn luyện hay không

| Phát hiện | Mô hình chưa huấn luyện | Mô hình đã huấn luyện |
|---|---|---|
| Lợi ích của lọc cùng buổi (CCTV → UAV, Rank-1) | +22,2 điểm (27,9 → 50,2) | +5,0 điểm với bộ ghép 3 (86,4 → 91,3) |
| Chiều UAV dễ hơn | UAV → CCTV (33,8 so với 26,5) | UAV → kính đeo (82,4 so với 79,8) |
| Độ cao bay (OSNet huấn luyện, TB) | — | Thấp 81,9 · vừa 79,7 · cao 78,5 |

Kết luận rút ra từ mô hình chưa huấn luyện, như "biết thời gian giúp tăng gần gấp đôi" hay "camera
cao dễ hơn", **không còn đúng** khi mô hình đã học trên dữ liệu đích.

## 6.3. Bàn giao (phiên 2, ngưỡng chốt trên phiên 1)

Dùng OSNet-AIN huấn luyện (11 MB, phù hợp chạy trên drone):

| Chiều | Điều kiện | Bàn giao đúng | Bàn giao sai | Từ chối | Đúng trong số lần giao | Nhầm khi vắng mục tiêu |
|---|---|---:|---:|---:|---:|---:|
| CCTV → UAV (849) | A: ngoại hình | 56,4% | 1,9% | 41,7% | 96,8% | 6,4% |
| CCTV → UAV (849) | B: + cùng buổi | **60,8%** | 1,3% | 37,9% | **97,9%** | 6,6% |
| Kính đeo → UAV (1.121) | A | 44,5% | 2,1% | 53,3% | 95,4% | 6,2% |
| Kính đeo → UAV (1.121) | B | 46,7% | 1,2% | 52,1% | 97,4% | 4,3% |

Với mô hình chưa huấn luyện (VN-08 bản đầu), CCTV → UAV điều kiện B chỉ bàn giao đúng 24,6%, độ đúng
trong số lần giao là 83,3%. Tỉ lệ nhận nhầm khi vắng mục tiêu ở phiên 2 đều **dưới mức 10%** đặt ra
trên phiên 1.

# 7. Giới hạn

- **Chưa có dữ liệu thực địa.** Mọi kết quả là trên AG-ReID.v2 (quay ở Úc) hoặc mô phỏng.
- **Chọn cấu hình trên tập test.** AG-ReID.v2 không có tập validation; cấu hình "tốt nhất" có phần lạc
  quan. Riêng ngưỡng bàn giao thì chọn trên phiên 1, đánh giá trên phiên 2.
- **So sánh với tác giả chưa ngang hàng:** 3 mô hình so với 1; xếp hạng lại mà bài gốc không dùng; mô
  hình `ain_tiep` khởi tạo từ checkpoint học trên dữ liệu khác.
- **Một seed** cho mỗi mô hình.
- **Mô phỏng định vị** dùng tham số giả định, trừ độ trôi máy quay.

# 8. Tái lập

```bash
G=<thư mục AG-ReID.v2>/AG-ReID.v2
P=<thư mục AG-ReID.v2>          # chứa 4 file exp*.txt
# 1. Huấn luyện
python src/train_agreid.py --goc $G --model osnet_ain_x1_0 --init imagenet --epoch 40 \
    --ra checkpoints/VN03b-ain-imagenet
python src/train_agreid.py --goc $G --model osnet_ain_x1_0 \
    --init models/osnet_ain_x1_0_dangguon_msdc.pth --epoch 20 --lr 1.5e-4 --khoi-dong 2 \
    --ra checkpoints/VN03b-ain-tiep
python src/train_agreid.py --goc $G --model bot_r50 --init imagenet --epoch 40 \
    --ra checkpoints/VN03b-bot-r50
# 2. Đánh giá, ghép mô hình, xếp hạng lại
python src/eval_nang_cap.py --goc $G --protocol-dir $P --ra predictions/VN03b-tong \
    --mo-hinh ain_dangguon=osnet_ain_x1_0:models/osnet_ain_x1_0_dangguon_msdc.pth \
    --mo-hinh ain_imagenet=osnet_ain_x1_0:checkpoints/VN03b-ain-imagenet/model.pth \
    --mo-hinh ain_tiep=osnet_ain_x1_0:checkpoints/VN03b-ain-tiep/model.pth \
    --mo-hinh bot_r50=bot_r50:checkpoints/VN03b-bot-r50/model.pth \
    --ghep ghep_2osnet=ain_imagenet+ain_tiep \
    --ghep ghep_bot_osnet=ain_imagenet+bot_r50 \
    --ghep ghep_3=ain_imagenet+ain_tiep+bot_r50 --rerank
# 3. Bàn giao với mô hình đã huấn luyện
python src/vn07_vn08_ban_giao.py --goc $P --ckpt checkpoints/VN03b-ain-imagenet/model.pth \
    --run-id VN0708-ain-huanluyen-20261018
```

Mã SHA256 của trọng số nằm trong `checkpoints/SHA256SUMS`. Nhật ký huấn luyện từng epoch nằm trong
`checkpoints/VN03b-*/train_log.json`.

# Tài liệu tham khảo

1. H. Nguyen et al., "AG-ReID.v2: Bridging Aerial and Ground Views for Person Re-identification,"
   *IEEE Trans. Information Forensics and Security*, vol. 19, pp. 2896–2908, 2024.
2. H. Luo et al., "Bag of Tricks and a Strong Baseline for Deep Person Re-identification," *CVPR
   Workshops*, 2019.
3. K. Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification," *ICCV*, 2019.
4. Z. Zhong et al., "Re-ranking Person Re-identification with k-reciprocal Encoding," *CVPR*, 2017.
