---
title: "TÁI LẬP KẾT QUẢ BÀI GỐC AG-ReID.v2 VÀ NÂNG CẤP MÔ HÌNH CỦA NHÓM"
---

**Đề tài con 2 (ĐT2):** Bàn giao mục tiêu từ camera mặt đất sang drone · **Mã việc:** VN-03b ·
**Người thực hiện:** Nguyễn Văn Vinh · **Ngày:** 16–17/10/2026

**Bài gốc:** H. Nguyen, K. Nguyen, S. Sridharan, C. Fookes, *AG-ReID.v2: Bridging Aerial and
Ground Views for Person Re-Identification*, IEEE TIFS 19:2896–2908, 2024 (arXiv 2401.02634v2),
Bảng VI.

# 1. Tóm tắt

| Câu hỏi | Trả lời |
|---|---|
| Có tái lập được kết quả của tác giả không? | **Có.** BoT ResNet-50 do nhóm huấn luyện cho Rank-1 81,6 · 86,3 · 82,4 · 82,6%. Tác giả công bố 80,7 · 86,1 · 79,5 · 82,7%. Ở 3/4 chiều, số của tác giả nằm trong khoảng tin cậy 95% của nhóm |
| Vì sao kết quả cũ của nhóm (VN-03) thấp? | **Vì chưa huấn luyện trên AG-ReID.v2.** Cùng mô hình OSNet-AIN, khi được huấn luyện thì Rank-1 trung bình tăng từ **27,1% lên 80,1%**. Pipeline đánh giá của nhóm không sai |
| Nhóm đạt tốt nhất bao nhiêu? | Ghép 3 mô hình: **Rank-1 trung bình 87,7%**. Thêm xếp hạng lại: **mAP trung bình 86,8%** |
| Có vượt tác giả không? | **Vượt mô hình cơ sở BoT, SBS của tác giả ở mọi chiều.** So với V2E, mô hình tốt nhất của tác giả: **mAP cao hơn 4–8 điểm**, nhưng **Rank-1 vẫn thấp hơn 0,7–4,0 điểm**, và hai bên chưa so ngang hàng (mục 6) |

![Hình 1. Tái lập BoT ResNet-50: số của nhóm (xanh, có khoảng tin cậy 95%) so với số tác giả công bố (cam).](hinh_vn03b/h1_tai_lap_bot.png)

# 2. Đã làm gì

**Tác giả không công bố mã huấn luyện.** Repo GitHub chỉ có mã đọc dữ liệu (`agreidtools`). Nhóm
dựng lại phần huấn luyện theo mô tả trong bài và theo khung BoT (Luo et al., 2019) mà bài dùng làm
mô hình cơ sở:

| Thành phần | Cấu hình |
|---|---|
| Dữ liệu | Thư mục `train_all`: **51.530 ảnh, 807 danh tính**. Danh tính là bộ ba người + buổi + độ cao, đúng như mã đọc dữ liệu của tác giả. **Không đọc tập test khi huấn luyện** |
| Ảnh đầu vào | 256 × 128; lật ngang, đệm rồi cắt ngẫu nhiên, xoá ngẫu nhiên một vùng |
| Lô | 16 người × 4 ảnh |
| Hàm mất mát | Cross-entropy làm mịn nhãn 0,1 + triplet lề 0,3 |
| Tối ưu | Adam, lr 3,5·10⁻⁴, khởi động 5 epoch rồi giảm dần; độ chính xác hỗn hợp |
| Phần cứng | RTX 3060 Laptop 6 GB; mỗi epoch 3–5 phút |

**Bốn mô hình đã huấn luyện và đánh giá:**

| Mô hình | Khởi tạo | Số epoch | Kích thước |
|---|---|---:|---:|
| OSNet-AIN zero-shot (VN-03) | Checkpoint đa nguồn, không học trên AG-ReID.v2 | — | 11 MB |
| OSNet-AIN học từ ImageNet | ImageNet | 40 | 11 MB |
| OSNet-AIN học tiếp | Checkpoint đa nguồn của nhóm | 20 | 11 MB |
| BoT ResNet-50 | ImageNet | 40 | 103 MB |

**Một lỗi đã gặp và đã sửa:** lần đầu dùng ResNet-50 của thư viện torchreid, mô hình **sụp**: độ
chính xác trên tập train đứng yên 2% suốt 7 epoch. Nguyên nhân là thiếu lớp **BNNeck**, thành
phần chính của BoT, giúp cross-entropy và triplet không kéo ngược nhau. Thêm BNNeck đúng như BoT
thì mô hình học bình thường: 72% sau 2 epoch, 99,7% sau 40 epoch.

**Đánh giá:** dùng lại đúng hàm đọc protocol, đọc ảnh và chấm điểm của VN-03. Pipeline mới tính lại
mô hình zero-shot ra Rank-1 33,74%, khớp với 33,62% của VN-03 (lệch nhỏ do suy luận fp16).

# 3. Kết quả đầy đủ

![Hình 2. Rank-1 và mAP theo bốn chiều. Cùng điều kiện như bài gốc, không dùng thông tin thời gian.](hinh_vn03b/h2_cac_muc.png)

**Rank-1 / mAP (%)**, cùng điều kiện với bài gốc:

| Cấu hình | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV |
|---|---|---|---|---|
| OSNet-AIN zero-shot (VN-03) | 33,8 / 22,2 | 26,5 / 15,6 | 27,9 / 19,5 | 20,1 / 13,4 |
| OSNet-AIN học tiếp từ checkpoint nhóm | 76,6 / 66,7 | 78,5 / 66,3 | 76,2 / 65,2 | 75,2 / 64,1 |
| OSNet-AIN học từ ImageNet | 79,8 / 68,5 | 82,4 / 70,4 | 78,0 / 67,7 | 80,0 / 68,9 |
| **BoT ResNet-50 tái lập** | **81,6 / 72,3** | **86,3 / 75,2** | **82,4 / 72,2** | **82,6 / 72,3** |
| Ghép 2 OSNet + lật ảnh | 83,0 / 74,4 | 84,7 / 75,8 | 81,8 / 73,7 | 82,8 / 74,0 |
| **Ghép 3 mô hình + lật ảnh** | **88,0** / 79,8 | **89,6** / 82,0 | **86,6** / 79,4 | **86,7** / 79,5 |
| **Ghép 3 + lật + xếp hạng lại** | 87,5 / **87,1** | 88,0 / **87,8** | 86,5 / **86,8** | 84,3 / **85,3** |
| *Tác giả · BoT ResNet-50* | *80,7 / 71,5* | *86,1 / 76,0* | *79,5 / 69,7* | *82,7 / 72,4* |
| *Tác giả · SBS ResNet-50 + thuộc tính* | *82,6 / 72,7* | *88,7 / 79,6* | *84,8 / 74,6* | *85,3 / 75,7* |
| *Tác giả · V2E (mô hình tốt nhất)* | *88,8 / 80,7* | *93,6 / 84,8* | *87,9 / 78,5* | *88,6 / 80,1* |

Khoảng tin cậy 95% của từng con số nằm trong `predictions/VN03b-tong/ket_qua_nang_cap.csv`.
Ví dụ: BoT tái lập, chiều CCTV → UAV có Rank-1 82,4 [80,6; 84,2].

# 4. Nguyên nhân chênh lệch, đã kiểm chứng bằng thí nghiệm

| Nguyên nhân | Bằng chứng | Mức ảnh hưởng |
|---|---|---|
| **Chưa huấn luyện trên AG-ReID.v2** | Cùng OSNet-AIN: zero-shot 27,1% → có huấn luyện 80,1% (Rank-1 trung bình) | **+53 điểm, nguyên nhân chính** |
| Cỡ mô hình | OSNet 2,2 triệu tham số: 80,1%. ResNet-50 khoảng 25 triệu tham số: 83,2% | +3 điểm |
| Kiến trúc chuyên biệt và thuộc tính (V2E) | V2E 89,7% so với BoT 82,2% (theo số của tác giả) | +7 điểm |
| Pipeline đánh giá | BoT tái lập khớp số tác giả; pipeline mới khớp VN-03 | Không đáng kể |

**Kết luận:** khoảng chênh trước đây gần như hoàn toàn do **chưa huấn luyện trên dữ liệu đích**.
Pipeline đánh giá của nhóm đúng.

# 5. Nâng cấp: cái gì có ích, cái gì không

![Hình 3. Rank-1 và mAP trung bình bốn chiều qua từng bước. Cột vàng dùng thêm thông tin thời gian.](hinh_vn03b/h3_tung_buoc.png)

| Bước | Rank-1 trung bình | mAP trung bình | Nhận xét |
|---|---:|---:|---|
| Zero-shot (VN-03) | 27,1 | 17,7 | Mốc ban đầu |
| + huấn luyện OSNet | 80,1 | 68,9 | **Bước quan trọng nhất** |
| BoT ResNet-50 | 83,2 | 73,0 | Mô hình lớn hơn: +3 điểm |
| + ghép 3 mô hình | 87,2 | 79,7 | **Có ích rõ:** ba mô hình sai ở chỗ khác nhau |
| + lật ảnh | 87,7 | 80,2 | Ích ít, dưới 1 điểm |
| + xếp hạng lại | 86,6 | **86,8** | **mAP +6,6** nhưng Rank-1 −1,1. Có lợi khi cần xếp đủ danh sách, không có lợi khi chỉ lấy hạng 1 |
| + lọc cùng buổi (*) | **91,9** | 87,1 | Dùng thêm thông tin thời gian, báo cáo riêng |

**Ba điều không như dự đoán:**

- **Học tiếp từ checkpoint của nhóm kém hơn học từ ImageNet** (76,6% so với 80,1%). Có thể do
  lịch huấn luyện ngắn hơn (20 so với 40 epoch, lr thấp hơn), hoặc do đặc trưng học từ dữ liệu cũ
  cản trở việc thích nghi. Chưa tách được hai khả năng này.
- **Lật ảnh gần như không giúp** khi mô hình đã học với ảnh lật ngẫu nhiên.
- **Xếp hạng lại không cải thiện Rank-1.** Nó chỉ đẩy các ảnh đúng còn lại lên cao hơn.

# 6. So với mô hình tốt nhất của tác giả (V2E)

| | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV |
|---|---:|---:|---:|---:|
| Rank-1: nhóm (ghép 3 + lật) − V2E | −0,7 | −4,0 | −1,2 | −1,9 |
| mAP: nhóm (ghép 3 + lật + xếp hạng lại) − V2E | **+6,4** | **+3,0** | **+8,3** | **+5,2** |

**Đọc đúng bảng này:**

- **Rank-1 chưa vượt V2E.** Khoảng chênh lớn nhất ở chiều UAV → kính đeo, 4,0 điểm.
- **mAP cao hơn V2E**, nhưng so sánh **chưa ngang hàng**:
  - Nhóm dùng **3 mô hình ghép lại**, còn V2E là một mô hình.
  - Nhóm dùng **xếp hạng lại**, là bước xử lý sau mà bài gốc không dùng. Nếu áp lên V2E, mAP của
    V2E nhiều khả năng cũng tăng.
- AG-ReID.v2 **không có tập validation riêng**. Tác giả và nhóm đều báo cáo trên tập test. Nhóm
  chọn tổ hợp tốt nhất sau khi xem kết quả test, nên con số "tốt nhất" có phần lạc quan.

**Cách nói đúng:** *"Mô hình tái lập của nhóm ngang mô hình cơ sở của tác giả; tổ hợp 3 mô hình
vượt các mô hình cơ sở và đạt mAP cao hơn V2E khi dùng xếp hạng lại, nhưng Rank-1 vẫn thấp hơn
V2E 1–4 điểm."*

# 7. Hai phát hiện làm thay đổi kết luận cũ của ĐT2

## 7.1. Lợi ích của "lọc cùng buổi" giảm mạnh khi mô hình đã mạnh

![Hình 4. Rank-1 chiều CCTV → UAV trước và sau khi chỉ giữ người cùng buổi, với bốn mô hình.](hinh_vn03b/h4_cung_buoi.png)

| Mô hình | Không lọc | Lọc cùng buổi | Tăng |
|---|---:|---:|---:|
| OSNet zero-shot | 27,9 | 50,2 | **+22,2** |
| OSNet có huấn luyện | 78,0 | 85,4 | +7,4 |
| BoT ResNet-50 | 82,4 | 88,3 | +5,9 |
| Ghép 3 mô hình | 86,4 | 91,3 | +5,0 |

Kết luận "biết thời gian trước thì độ chính xác **gần gấp đôi**" (slide 11) **chỉ đúng với mô hình
chưa huấn luyện tại chỗ**. Với mô hình đã huấn luyện, lợi ích còn **+5 đến +7 điểm**: vẫn có ý
nghĩa, nhưng nhỏ hơn nhiều.

**Ý nghĩa cho drone:** ở khuôn viên Đại Nam, mô hình nhiều khả năng vẫn ở tình huống "chưa quen
dữ liệu" (học ở nơi khác, dùng ở đây). Vì vậy định vị trước vẫn rất quan trọng. Nhưng khi có dữ
liệu tại chỗ để huấn luyện, vai trò của nó giảm. **Bài 1 phải báo cáo cả hai chế độ.**

## 7.2. "Camera cao tốt hơn" chỉ đúng khi chưa huấn luyện

| | UAV → CCTV | UAV → kính đeo | Camera nào tốt hơn |
|---|---:|---:|---|
| OSNet zero-shot | 33,8 | 26,5 | CCTV (cao) |
| OSNet có huấn luyện | 79,8 | 82,4 | Kính đeo |
| BoT ResNet-50 | 81,6 | 86,3 | Kính đeo |
| Tác giả V2E | 88,8 | 93,6 | Kính đeo |

Thí nghiệm của chính nhóm khẳng định điều báo cáo so sánh trước đã nghi ngờ: thứ tự **đảo
ngược** sau khi huấn luyện. Nguyên lý "nâng camera" chỉ nên nói kèm điều kiện *"khi mô hình chưa
được huấn luyện trên dữ liệu tại chỗ"*. Ngoài ra, gallery hai chiều có kích thước khác nhau (6.347
so với 12.912 ảnh), nên phép so này vẫn chưa hoàn toàn có kiểm soát.

# 8. Cách khắc phục và việc tiếp theo

| # | Việc | Vì sao |
|---|---|---|
| 1 | **Sửa slide 9, 10, 11** | Thêm điều kiện "chưa huấn luyện tại chỗ" cho hai kết luận ×2 và "camera cao tốt hơn"; thêm kết quả có huấn luyện |
| 2 | **Chạy lại VN-04 → VN-08 với mô hình đã huấn luyện** | Ngưỡng bàn giao, tỉ lệ từ chối và phân tích lỗi sẽ khác hẳn khi Rank-1 khoảng 80% thay vì khoảng 28% |
| 3 | **Chọn mô hình cho drone:** OSNet-AIN có huấn luyện | 11 MB, khoảng 2,2 triệu tham số, Rank-1 khoảng 80%. BoT (103 MB) tốt hơn 3 điểm nhưng nặng gấp 10 lần. Ghép 3 mô hình chỉ hợp chạy trên máy chủ mặt đất |
| 4 | **Đánh giá trên dữ liệu pilot** | Câu hỏi thật của đề tài: mô hình học trên AG-ReID.v2 (Úc) còn bao nhiêu khi dùng ở Đại Nam |
| 5 | Muốn vượt V2E về Rank-1 | Huấn luyện dài hơn (120 epoch như BoT), backbone IBN hoặc transformer (ViT), thêm thuộc tính. Cần GPU mạnh hơn hoặc nhiều thời gian hơn |
| 6 | Tách một phần tập train làm validation | Để chọn cấu hình mà không nhìn tập test; con số cuối sẽ không còn lạc quan |

# 9. Tái lập

```bash
PY=python   # môi trường đã cài requirements.txt
G=D:/Data/AG-ReID.v2/AG-ReID.v2
$PY src/train_agreid.py --goc $G --model osnet_ain_x1_0 --init imagenet --ra checkpoints/VN03b-ain-imagenet --epoch 40
$PY src/train_agreid.py --goc $G --model bot_r50 --init imagenet --ra checkpoints/VN03b-bot-r50 --epoch 40
$PY src/eval_nang_cap.py --goc $G --protocol-dir D:/Data/AG-ReID.v2 --ra predictions/VN03b-tong --mo-hinh ... --ghep ... --rerank
python src/bao_cao_vn03b.py
```

| Thành phần | Nơi lưu |
|---|---|
| Mã huấn luyện, đánh giá | `src/train_agreid.py`, `src/eval_nang_cap.py`, `src/bao_cao_vn03b.py` |
| Nhật ký huấn luyện | `checkpoints/VN03b-*/train_log.json` (trọng số không đưa lên git) |
| Kết quả, kèm khoảng tin cậy | `predictions/VN03b-tong/ket_qua_nang_cap.csv` |
| Số của tác giả, có ghi nguồn | `reports/hinh_so_sanh/so_sanh_bai_goc.csv` |
