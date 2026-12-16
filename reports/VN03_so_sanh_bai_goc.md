---
title: "SO SÁNH KẾT QUẢ AG-ReID.v2 CỦA NHÓM VỚI BÀI GỐC CỦA TÁC GIẢ"
---

**Đề tài con 2 (ĐT2):** Bàn giao mục tiêu từ camera mặt đất sang drone · **Người lập:**
Nguyễn Văn Vinh · **Ngày:** 13/10/2026

**Bài gốc:** H. Nguyen, K. Nguyen, S. Sridharan, C. Fookes, *AG-ReID.v2: Bridging Aerial and
Ground Views for Person Re-Identification*, IEEE Transactions on Information Forensics and
Security, tập 19, tr. 2896–2908, 2024 (arXiv 2401.02634v2). Số liệu của tác giả lấy từ
**Bảng VI** của bài.

# 1. Tóm tắt

- Nhóm và tác giả dùng **cùng một tập kiểm tra**: cùng 4 protocol, cùng số ảnh truy vấn và
  gallery đến từng ảnh. Vì vậy hai bên **đo trên cùng một thước**.
- Kết quả của nhóm **thấp hơn nhiều**: Rank-1 20–34% so với 64–94% của tác giả. Lý do chính
  là **nhóm không huấn luyện mô hình trên bộ dữ liệu này (zero-shot)**, còn mọi mô hình trong
  bài gốc đều được huấn luyện trên chính tập train của AG-ReID.v2.
- Hai con số trả lời **hai câu hỏi khác nhau**. Tác giả hỏi: *"học trên bộ này thì đạt bao
  nhiêu?"*. Nhóm hỏi: *"đem mô hình sang môi trường chưa từng thấy thì còn bao nhiêu?"*, đúng
  tình huống khi triển khai ở khuôn viên trường.
- **Cải thiện được**: huấn luyện lại trên tập train sẽ tăng mạnh, có thể lên ngang các mô hình
  cơ sở trong bài gốc. **Vượt mô hình V2E của tác giả trên chính bảng đó thì khó**, và cũng
  không phải mục tiêu phù hợp của đề tài. Mục 6 nói rõ nên "vượt" theo hướng nào.

# 2. Hai kết quả đặt cạnh nhau

![Hình 1. Rank-1 trên bốn chiều. Xám, xanh: nhóm, không huấn luyện trên AG-ReID.v2. Cam: tác giả, có huấn luyện trên tập train AG-ReID.v2.](hinh_so_sanh/so_sanh_rank1.png)

**Rank-1 (%)**

| Mô hình | Huấn luyện trên AG-ReID.v2 | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV |
|---|---|---:|---:|---:|---:|
| OSNet MSMT17 (nhóm) | Không | 9,55 | 8,78 | 9,00 | 8,72 |
| **OSNet-AIN đa nguồn (nhóm)** | **Không** | **33,62** | **26,53** | **27,89** | **20,13** |
| Swin (tác giả) | Có | 68,76 | 68,49 | 68,80 | 64,40 |
| BoT ResNet-50 (tác giả) | Có | 80,73 | 86,06 | 79,46 | 82,69 |
| SBS ResNet-50 + thuộc tính (tác giả) | Có | 82,56 | 88,74 | 84,80 | 85,26 |
| **V2E ViT (mô hình của tác giả)** | **Có** | **88,77** | **93,62** | **87,86** | **88,61** |

**mAP (%)**

| Mô hình | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV |
|---|---:|---:|---:|---:|
| OSNet-AIN đa nguồn (nhóm) | 22,22 | 15,64 | 19,44 | 13,42 |
| BoT ResNet-50 (tác giả) | 71,49 | 75,98 | 69,67 | 72,41 |
| V2E ViT (tác giả) | 80,72 | 84,85 | 78,51 | 80,11 |

Bảng đầy đủ 9 mô hình của tác giả, kèm nguồn trích, nằm trong
`reports/hinh_so_sanh/so_sanh_bai_goc.csv`.

# 3. Những gì giống nhau: cùng một thước đo

| Hạng mục | Bài gốc | Nhóm | Khớp |
|---|---|---|---|
| Protocol | 4 file `exp1`, `exp2`, `exp4`, `exp5` | Dùng nguyên, không sửa | Có |
| Số ảnh truy vấn | 2.356 · 2.209 · 1.811 · 2.340 | 2.356 · 2.209 · 1.811 · 2.340 | **Khớp từng ảnh** |
| Số ảnh gallery | 6.347 · 12.912 · 14.362 · 12.568 | Như bài gốc | **Khớp** |
| Danh tính | Bộ ba người + buổi + độ cao (P + T + A) | Như bài gốc | Có |
| Chỉ số | Rank-1, mAP | Rank-1, mAP, kèm khoảng tin cậy 95% | Có |

Pipeline của nhóm cũng đã được kiểm tra riêng: chạy với trọng số ImageNet (chưa học nhận lại
người) chỉ đạt Rank-1 6,41%. Như vậy script tính đúng, con số 33,62% không phải do lỗi tính.

# 4. Vì sao kết quả khác nhau

Xếp theo mức ảnh hưởng, từ lớn đến nhỏ:

| # | Khác biệt | Bài gốc | Nhóm | Ảnh hưởng |
|---|---|---|---|---|
| 1 | **Có học trên chính bộ dữ liệu không** | Học trên 807 danh tính của tập train: cùng khu vực, cùng camera, cùng thời tiết, cùng kiểu trang phục với tập test | **Không.** Mô hình chưa từng thấy ảnh nào của AG-ReID.v2 | **Lớn nhất.** Đây là khoảng cách giữa "cùng miền" và "khác miền" |
| 2 | Cỡ mô hình | ResNet-50 (~25 triệu tham số), ViT, Swin | OSNet x1.0 (~2,2 triệu tham số), chọn vì nhẹ, hợp chạy trên thiết bị nhỏ | Vừa |
| 3 | Thủ thuật huấn luyện | Triplet loss, nhiều góc nhìn, thêm 88 thuộc tính (V2E) | Không có, chỉ dùng trọng số công bố sẵn | Vừa |
| 4 | Thiết kế riêng cho mặt đất – trên cao | V2E có nhánh xử lý riêng theo góc nhìn | OSNet là mô hình chung | Nhỏ đến vừa |

**Đọc bảng thế nào.** Ngay mô hình yếu nhất của tác giả (Swin, 64–69%) đã cao gấp đôi mô hình
tốt nhất của nhóm. Khoảng chênh này chủ yếu do **mục 1**, không phải do pipeline của nhóm kém.
Mô hình nào học trên chính bộ dữ liệu cũng vượt xa mô hình chưa học.

# 5. Một phát hiện cần sửa trong cách nói của nhóm

Trong kết quả của nhóm, camera đặt cao (CCTV) khớp với drone **tốt hơn** kính đeo:
33,62% so với 26,53%. Nhóm đã rút ra nguyên lý *"nâng camera, hạ drone"*.

**Trong bảng của tác giả, thứ tự này ngược lại.** Sau khi huấn luyện, kính đeo lại tốt hơn
hoặc ngang CCTV: V2E đạt 93,62% với UAV → kính đeo, so với 88,77% với UAV → CCTV.

Hai cách hiểu, chưa phân định được:

- **Camera cao giúp nhiều khi mô hình chưa quen dữ liệu.** Khi đã học trên dữ liệu thì mô hình
  tự học được cách nối hai góc nhìn, nên lợi thế của camera cao mất đi.
- **So hai chiều không công bằng.** Gallery của UAV → CCTV có 6.347 ảnh, còn của UAV → kính đeo
  có 12.912 ảnh. Gallery nhỏ hơn thì dễ hơn. Ở cặp chiều ngược lại (CCTV → UAV 14.362 ảnh, kính
  đeo → UAV 12.568 ảnh), CCTV vẫn tốt hơn dù gallery lớn hơn. Như vậy kết luận của nhóm có căn
  cứ một phần, nhưng chưa phải phép so có kiểm soát.

**Cách nói đúng từ nay:** *"Khi mô hình chưa được huấn luyện trên dữ liệu tại chỗ, camera đặt
cao khớp với drone tốt hơn."* Không nói chung chung rằng camera cao luôn tốt hơn. Việc đặt máy
mặt đất cao trong pilot vẫn đúng, vì pilot đúng là tình huống chưa huấn luyện tại chỗ.

# 6. Có cải thiện được không? Có vượt tác giả được không?

## 6.1. Cải thiện được: huấn luyện lại trên tập train

- Thư mục `train_all/` (807 danh tính, 51.530 ảnh) đã có sẵn trên máy. RTX 3060 6 GB đủ để huấn
  luyện OSNet với ảnh 256 × 128.
- Kỳ vọng hợp lý: tăng mạnh so với zero-shot. Các mô hình cơ sở của tác giả, khi học trên tập
  này, đạt khoảng 64–89% Rank-1. **Con số cụ thể của OSNet phải chạy mới biết**, tài liệu này
  không dự đoán.
- Việc này cho nhóm một mô hình đối chứng có huấn luyện, chạy trên **đúng pipeline của nhóm**.
  Khi đó so được trực tiếp với bảng của tác giả.

## 6.2. Vượt mô hình V2E trên chính bảng của tác giả: khó, và không nên là mục tiêu

- V2E là mô hình chuyên biệt, dùng ViT và 88 thuộc tính, đạt 88–94% Rank-1. Muốn vượt cần mô
  hình lớn hơn, thời gian thử nghiệm dài, và GPU mạnh hơn máy hiện có.
- Từ 2024 đã có thêm các bài khác đánh giá trên AG-ReID.v2 (tìm thấy trên arXiv: SD-ReID năm
  2025, VR3D năm 2026, View-Aware Semantic Alignment năm 2026). Nhóm **chưa đọc số liệu của các
  bài này**. Nếu muốn so, phải đọc và trích đúng.
- Đề tài cần mô hình **nhẹ, chạy được trên thiết bị gắn drone**, không cần đứng đầu bảng xếp
  hạng.

## 6.3. Hướng "vượt" hợp lý: thứ bài gốc chưa làm

| Hướng | Bài gốc | Nhóm có thể làm |
|---|---|---|
| **Thu hẹp ứng viên theo thời gian, vị trí** | Không dùng | Đã có: ×2 ở chế độ zero-shot. **Cần đo thêm trên mô hình có huấn luyện**, xem lợi ích còn bao nhiêu |
| **Đánh giá khi chuyển sang nơi khác** | Không làm, train và test cùng khu vực | Đánh giá trên pilot khuôn viên Đại Nam. Ở đây mô hình của tác giả cũng là "chưa học tại chỗ" |
| **Ngưỡng bàn giao an toàn** | Không làm, chỉ báo cáo xếp hạng | Đã có: nhận nhầm khi mục tiêu vắng mặt 7,42%, dưới mức 10% |
| **Khoảng tin cậy, so sánh cặp** | Không báo cáo | Đã có cho mọi con số |

Lưu ý khi báo cáo: kết quả "có thu hẹp ứng viên" **không được đặt cùng cột** với số của tác giả
như thể cùng một phép đo. Phải ghi rõ là dùng thêm thông tin thời gian, vị trí mà bài gốc không
dùng.

# 7. Đề xuất thí nghiệm tiếp

| # | Thí nghiệm | Trả lời câu hỏi gì | Tài nguyên |
|---|---|---|---|
| 1 | Huấn luyện OSNet-AIN trên `train_all`, đánh giá bằng đúng pipeline VN-03 | Pipeline nhóm cho kết quả ngang các mô hình cơ sở của tác giả không | RTX 3060, vài giờ |
| 2 | Áp dụng lọc "cùng buổi" lên mô hình ở thí nghiệm 1 | Lợi ích ×2 còn không khi mô hình đã mạnh | Chỉ tính lại, không cần GPU |
| 3 | So CCTV với kính đeo trên **cùng một tập truy vấn UAV, cùng cỡ gallery** | Camera cao có thật sự tốt hơn không, sau khi cân bằng gallery | Chỉ tính lại |
| 4 | Chạy mô hình ở thí nghiệm 1 trên dữ liệu pilot | Học ở Úc, dùng ở Đại Nam thì còn bao nhiêu | Cần pilot |

Thí nghiệm 2 và 3 làm ngay được từ kết quả thô đã lưu. Thí nghiệm 1 là điều kiện để so công bằng
với bài gốc, đồng thời là "mô hình đối chứng" cần cho hướng phát triển.

# 8. Nói thế nào khi bị hỏi "sao thấp hơn bài gốc nhiều vậy"

> "Chúng tôi dùng đúng tập kiểm tra của tác giả, khớp đến từng ảnh, nhưng **không huấn luyện
> lại trên bộ dữ liệu này**. Mọi mô hình trong bài gốc đều được học trên chính tập train của nó,
> nên hai con số trả lời hai câu hỏi khác nhau. Con số của chúng tôi gần với tình huống triển
> khai ở khuôn viên trường, nơi mô hình chưa từng thấy dữ liệu. Bước tiếp theo là huấn luyện lại
> để có số so được trực tiếp với tác giả."

---

*Tái lập:* `python src/so_sanh_bai_goc.py` · số của nhóm đọc từ
`metrics/ket_qua_chuan.csv` · số của tác giả chép từ Bảng VI, ghi nguồn trong CSV.
