---
title: "BÁO CÁO ĐỐI CHIẾU KẾT QUẢ NHẬN LẠI NGƯỜI TRÊN AG-ReID.v2: NHÓM VÀ TÁC GIẢ"
---

**Đề tài NCKH:** *Nghiên cứu và phát triển drone có khả năng theo dõi người thông qua mô tả bằng
lời nói* · **Đề tài con 2:** Bàn giao mục tiêu từ camera mặt đất sang drone

**Người thực hiện:** Nguyễn Văn Vinh · **Ngày:** 17/10/2026 · **Mã việc:** VN-03b

**Bài gốc được đối chiếu:** H. Nguyen, K. Nguyen, S. Sridharan, C. Fookes, *AG-ReID.v2: Bridging
Aerial and Ground Views for Person Re-Identification*, IEEE Transactions on Information Forensics
and Security, tập 19, tr. 2896–2908, 2024 (arXiv 2401.02634v2). Số liệu của tác giả lấy nguyên văn
từ **Bảng VI** của bài.

# 1. Kết luận nhanh

| Câu hỏi | Trả lời ngắn |
|---|---|
| Mô hình tốt nhất của nhóm đạt bao nhiêu? | **Rank-1 87,7%**, **mAP 80,2%** (ghép 3 mô hình). Thêm xếp hạng lại thì **mAP 86,8%** |
| Mô hình tốt nhất của tác giả (V2E) đạt bao nhiêu? | **Rank-1 89,7%**, **mAP 81,0%** |
| Nhóm hơn tác giả ở đâu? | **Hơn cả 8 mô hình cơ sở** trong bảng của tác giả. **mAP cao hơn V2E 3–8 điểm** khi dùng xếp hạng lại |
| Nhóm kém tác giả ở đâu? | **Rank-1 thấp hơn V2E 0,7–4,0 điểm** ở cả 4 chiều |
| Pipeline của nhóm có đúng không? | **Đúng.** BoT ResNet-50 nhóm tự huấn luyện cho kết quả khớp số tác giả công bố |
| Vì sao kết quả cũ (VN-03) chỉ 27%? | Vì **chưa huấn luyện** trên AG-ReID.v2. Huấn luyện xong thì lên 80% |

*Các con số là trung bình 4 chiều camera, trừ khi ghi khác. Rank-1: tỉ lệ ảnh xếp hạng nhất đúng
người cần tìm. mAP: điểm tổng hợp xét thứ hạng của mọi ảnh đúng.*

# 2. Bối cảnh: vì sao phải đối chiếu

Trong đề tài, ĐT2 cần **nhận lại một người giữa camera mặt đất và drone**. Nhóm đo khả năng này trên
**AG-ReID.v2**, bộ dữ liệu quốc tế có ảnh cùng một người từ ba loại camera: drone bay 15–45 m, CCTV
đặt cao khoảng 3 m, và kính đeo ngang tầm mắt khoảng 1,5 m.

Lần đo đầu (VN-03, ngày 05/10) cho Rank-1 chỉ khoảng 27%, trong khi bài gốc công bố 64–94%. Cần trả
lời hai câu hỏi:

1. Con số thấp là do **cách đo của nhóm sai**, hay do **khác điều kiện**?
2. Nếu nhóm làm đúng như tác giả, **nhóm đạt bao nhiêu**, và **cải tiến được tới đâu**?

# 3. Cách đối chiếu

![Hình 1. Quy trình: nhóm tự huấn luyện, đánh giá trên đúng tập test của tác giả, rồi đối chiếu với Bảng VI.](hinh_vn03b/d1_quy_trinh.png)

**Điều kiện để so công bằng:**

| Hạng mục | Tác giả | Nhóm | Giống nhau |
|---|---|---|---|
| Tập test | 4 protocol gốc | Dùng nguyên, không sửa | Có. Số ảnh khớp từng ảnh: 2.356 · 2.209 · 1.811 · 2.340 truy vấn |
| Tập train | 807 danh tính | Như tác giả, 51.530 ảnh | Có |
| Danh tính | Người + buổi + độ cao | Như tác giả | Có |
| Chỉ số | Rank-1, mAP | Rank-1, mAP, **kèm khoảng tin cậy 95%** | Có, nhóm báo cáo thêm khoảng tin cậy |
| Mã huấn luyện | **Không công bố** | Nhóm tự dựng theo mô tả trong bài | Gần giống, không chắc trùng hoàn toàn |

**Những gì nhóm đã làm:**

- Huấn luyện **3 mô hình**: OSNet-AIN từ ImageNet, OSNet-AIN học tiếp từ checkpoint cũ của nhóm, và
  BoT ResNet-50 (cùng loại với mô hình cơ sở trong bài gốc).
- Thử **3 cách nâng cấp lúc suy luận**: ghép đặc trưng nhiều mô hình, lật ảnh, xếp hạng lại.
- Tổng cộng đánh giá **41 cấu hình × 4 chiều**. Mọi con số đều có trong file kết quả.

# 4. Kết quả: của nhóm bao nhiêu, của tác giả bao nhiêu

## 4.1. Bảng đầy đủ theo từng chiều

**Rank-1 / mAP (%)**:

| Mô hình | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV | **Trung bình** |
|---|---|---|---|---|---|
| **Nhóm** · OSNet zero-shot (VN-03 cũ) | 33,8 / 22,2 | 26,5 / 15,6 | 27,9 / 19,5 | 20,1 / 13,4 | **27,1 / 17,7** |
| **Nhóm** · OSNet-AIN có huấn luyện | 79,8 / 68,5 | 82,4 / 70,4 | 78,0 / 67,7 | 80,0 / 68,9 | **80,1 / 68,9** |
| **Nhóm** · BoT ResNet-50 tái lập | 81,6 / 72,3 | 86,3 / 75,2 | 82,4 / 72,2 | 82,6 / 72,3 | **83,2 / 73,0** |
| **Nhóm** · Ghép 3 mô hình + lật | 88,0 / 79,8 | 89,6 / 82,0 | 86,6 / 79,4 | 86,7 / 79,5 | **87,7 / 80,2** |
| **Nhóm** · Ghép 3 + lật + xếp hạng lại | 87,5 / 87,1 | 88,0 / 87,8 | 86,5 / 86,8 | 84,3 / 85,3 | **86,6 / 86,8** |
| Tác giả · Swin | 68,8 / 57,7 | 68,5 / 56,1 | 68,8 / 57,7 | 64,4 / 53,9 | 67,6 / 56,4 |
| Tác giả · HRNet-18 | 75,2 / 65,1 | 76,3 / 66,2 | 76,2 / 66,2 | 76,2 / 66,2 | 76,0 / 65,9 |
| Tác giả · SwinV2 | 76,4 / 66,1 | 80,1 / 69,1 | 77,1 / 62,1 | 74,5 / 65,6 | 77,0 / 65,7 |
| Tác giả · BoT ResNet-50 | 80,7 / 71,5 | 86,1 / 76,0 | 79,5 / 69,7 | 82,7 / 72,4 | 82,2 / 72,4 |
| Tác giả · BoT + thuộc tính | 81,4 / 72,2 | 86,7 / 76,7 | 80,2 / 70,4 | 83,3 / 73,1 | 82,9 / 73,1 |
| Tác giả · MGN ResNet-50 | 82,1 / 70,2 | 88,1 / 78,7 | 84,2 / 72,4 | 84,1 / 73,7 | 84,6 / 73,7 |
| Tác giả · SBS ResNet-50 | 82,0 / 72,0 | 88,1 / 78,9 | 84,1 / 73,9 | 84,7 / 75,0 | 84,7 / 75,0 |
| Tác giả · SBS + thuộc tính | 82,6 / 72,7 | 88,7 / 79,6 | 84,8 / 74,6 | 85,3 / 75,7 | 85,3 / 75,7 |
| **Tác giả · V2E** (mô hình đề xuất) | 88,8 / 80,7 | 93,6 / 84,8 | 87,9 / 78,5 | 88,6 / 80,1 | **89,7 / 81,0** |

![Hình 2. Rank-1 và mAP theo bốn chiều: các mức của nhóm so với V2E của tác giả.](hinh_vn03b/h2_cac_muc.png)

## 4.2. Xếp hạng chung với các mô hình của tác giả

![Hình 3. Rank-1 trung bình 4 chiều. Xanh và xanh lá: nhóm. Cam nhạt: mô hình cơ sở của tác giả. Cam đậm: V2E.](hinh_vn03b/h5_xep_hang_rank1.png)

![Hình 4. mAP trung bình 4 chiều, cùng cách tô màu.](hinh_vn03b/h5_xep_hang_map.png)

**Đọc hai hình xếp hạng:**

- Theo **Rank-1**, tổ hợp tốt nhất của nhóm **đứng thứ hai trên 14 mô hình**, chỉ sau V2E. Nó vượt
  cả 8 mô hình cơ sở của tác giả.
- Theo **mAP**, tổ hợp có xếp hạng lại của nhóm **đứng thứ nhất**, cao hơn V2E 5,8 điểm (trung bình).
- Một **OSNet-AIN đơn**, mô hình nhỏ nhất, đã vượt Swin, HRNet-18 và SwinV2 của tác giả.

# 5. Nhóm hơn ở mặt nào, kém ở mặt nào

![Hình 5. Chênh lệch của nhóm so với tác giả (điểm phần trăm). Xanh: nhóm cao hơn. Đỏ: nhóm thấp hơn.](hinh_vn03b/h6_chenh_lech.png)

## 5.1. Nhóm hơn

| Mặt | Chi tiết | Ý nghĩa |
|---|---|---|
| **Xếp đủ danh sách ứng viên (mAP)** | Ghép 3 + xếp hạng lại: mAP cao hơn V2E **+6,4 · +3,0 · +8,3 · +5,2** điểm | Khi cần đưa **cả danh sách** người có thể đúng cho người duyệt, danh sách của nhóm đặt người đúng lên cao hơn. Đây đúng là cách hệ thống bàn giao sẽ dùng: gợi ý vài ứng viên, người duyệt xác nhận |
| **Vượt mọi mô hình cơ sở** | Ghép 3 + lật cao hơn SBS + thuộc tính (mô hình cơ sở tốt nhất) **+2,4 Rank-1, +4,5 mAP** trung bình | Không cần kiến trúc mới. Chỉ cần huấn luyện đúng và ghép các mô hình sẵn có |
| **Mô hình nhẹ mà vẫn tốt** | OSNet-AIN 11 MB đạt 80,1%, hơn Swin (67,6%), HRNet-18 (76,0%), SwinV2 (77,0%) | Mô hình này **chạy được trên máy tính nhỏ gắn drone** |
| **Báo cáo đầy đủ hơn** | Mọi con số kèm khoảng tin cậy 95%, có kiểm chứng tái lập | Bài gốc không báo cáo khoảng tin cậy. Số của nhóm kiểm tra lại được |

## 5.2. Nhóm kém

| Mặt | Chi tiết | Nguyên nhân |
|---|---|---|
| **Đoán đúng ngay lần đầu (Rank-1)** | Thấp hơn V2E **−0,7 · −4,0 · −1,2 · −1,9** điểm | V2E dùng ViT và 88 thuộc tính (giới tính, trang phục…) để nối hai góc nhìn. Nhóm không dùng thuộc tính |
| **Chiều UAV → kính đeo** | Kém nhất, −4,0 điểm | Đây là chiều V2E mạnh nhất (93,6%). Thuộc tính giúp nhiều khi gallery lớn (12.912 ảnh) |
| **Xếp hạng lại làm giảm Rank-1** | −1,3 đến −5,6 điểm so với V2E khi bật | Xếp hạng lại kéo ảnh đúng lên giữa danh sách nhưng đôi khi đẩy ảnh đúng ở hạng 1 xuống |

## 5.3. So sánh này có công bằng không

| Điểm | Ảnh hưởng |
|---|---|
| Nhóm **ghép 3 mô hình**, V2E là **1 mô hình** | Nhóm có lợi thế. Ở mức một mô hình, BoT của nhóm (83,2%) ngang BoT của tác giả (82,2%) và thấp hơn V2E |
| Nhóm dùng **xếp hạng lại**, bài gốc không dùng | Lợi thế về mAP của nhóm có phần do bước này. Áp lên V2E thì V2E cũng có thể tăng |
| AG-ReID.v2 **không có tập validation** | Nhóm chọn cấu hình tốt nhất sau khi xem kết quả test, nên con số "tốt nhất" có phần lạc quan |
| Mã huấn luyện của tác giả không công bố | Cấu hình của nhóm có thể khác chi tiết. Kết quả khớp cho thấy khác biệt nếu có là nhỏ |

**Cách nói đúng:** *"Nhóm tái lập được mô hình cơ sở của tác giả; tổ hợp 3 mô hình vượt mọi mô hình
cơ sở; so với V2E thì mAP cao hơn nhờ xếp hạng lại, còn Rank-1 vẫn thấp hơn 1–4 điểm."*

# 6. Tái lập: chứng minh pipeline của nhóm đúng

![Hình 6. BoT ResNet-50: nhóm tự huấn luyện (xanh, có khoảng tin cậy 95%) và tác giả công bố (cam).](hinh_vn03b/h1_tai_lap_bot.png)

| BoT ResNet-50 | UAV → CCTV | UAV → kính đeo | CCTV → UAV | Kính đeo → UAV |
|---|---|---|---|---|
| Nhóm · Rank-1 [KTC 95%] | 81,6 [79,9; 82,9] | 86,3 [84,8; 87,8] | 82,4 [80,6; 84,2] | 82,6 [80,9; 84,0] |
| Tác giả · Rank-1 | 80,7 | 86,1 | 79,5 | 82,7 |
| Nằm trong khoảng tin cậy? | Có | Có | Không (nhóm cao hơn 2,9) | Có |

Ba trên bốn chiều khớp trong sai số thống kê. Chiều CCTV → UAV nhóm cao hơn một chút. **Ý nghĩa:**
cách đo của nhóm đúng; kết quả thấp của VN-03 không phải do lỗi tính.

**Một lỗi đã gặp khi tái lập:** lần đầu thiếu lớp **BNNeck** (thành phần chính của BoT), mô hình
không học được: độ chính xác huấn luyện đứng yên 2% suốt 7 epoch. Thêm BNNeck đúng như BoT thì mô
hình học bình thường, đạt 99,7% trên tập train.

# 7. Từng bước cải tiến đóng góp bao nhiêu

![Hình 7. Rank-1 và mAP trung bình 4 chiều qua từng bước. Cột vàng: dùng thêm thông tin thời gian, không so trực tiếp với tác giả.](hinh_vn03b/h3_tung_buoc.png)

| Bước | Rank-1 | Tăng | mAP | Tăng | Nhận xét |
|---|---:|---:|---:|---:|---|
| OSNet zero-shot (VN-03) | 27,1 | — | 17,7 | — | Mốc cũ |
| Huấn luyện trên AG-ReID.v2 | 80,1 | **+53,0** | 68,9 | **+51,2** | **Quan trọng nhất** |
| Đổi sang BoT ResNet-50 | 83,2 | +3,1 | 73,0 | +4,1 | Mô hình lớn hơn 10 lần |
| Ghép 3 mô hình | 87,2 | +4,0 | 79,7 | +6,7 | Mỗi mô hình sai ở chỗ khác nhau |
| Lật ảnh | 87,7 | +0,5 | 80,2 | +0,5 | Ích ít |
| Xếp hạng lại | 86,6 | −1,1 | 86,8 | **+6,6** | Lợi cho danh sách, hại cho hạng 1 |
| Lọc cùng buổi (*) | 91,9 | +4,2 | 87,1 | +6,9 | Dùng thêm thông tin thời gian |

(*) Dòng cuối dùng thông tin **thời gian quay** mà bài gốc không dùng, nên **không được đặt chung
cột** với số của tác giả.

# 8. Hai phát hiện quan trọng cho đề tài

## 8.1. Lợi ích của "biết thời gian trước" phụ thuộc vào mô hình

![Hình 8. Rank-1 CCTV → UAV trước và sau khi chỉ giữ người cùng buổi quay.](hinh_vn03b/h4_cung_buoi.png)

| Mô hình | Không lọc | Lọc cùng buổi | Tăng |
|---|---:|---:|---:|
| OSNet zero-shot | 27,9 | 50,2 | **+22,2 (gần ×2)** |
| OSNet có huấn luyện | 78,0 | 85,4 | +7,4 |
| BoT ResNet-50 | 82,4 | 88,3 | +5,9 |
| Ghép 3 mô hình | 86,4 | 91,3 | +5,0 |

**Ý nghĩa:** kết luận trước đây *"biết thời gian trước thì độ chính xác gần gấp đôi"* **chỉ đúng
khi mô hình chưa quen dữ liệu**. Khi đã huấn luyện tại chỗ, lợi ích còn khoảng +5 đến +7 điểm.
Ở khuôn viên Đại Nam, nếu chưa có dữ liệu để huấn luyện, mô hình sẽ ở tình huống "chưa quen", nên
định vị trước vẫn rất quan trọng.

## 8.2. "Camera đặt cao tốt hơn" đảo ngược sau khi huấn luyện

| Rank-1 (%) | UAV → CCTV (cao 3 m) | UAV → kính đeo (1,5 m) | Tốt hơn |
|---|---:|---:|---|
| OSNet zero-shot | 33,8 | 26,5 | CCTV |
| OSNet có huấn luyện | 79,8 | 82,4 | Kính đeo |
| BoT ResNet-50 (nhóm) | 81,6 | 86,3 | Kính đeo |
| V2E (tác giả) | 88,8 | 93,6 | Kính đeo |

**Ý nghĩa:** nguyên lý "nâng camera" chỉ đúng **khi mô hình chưa được huấn luyện tại chỗ**. Cần sửa
slide 9, 10, 11 cho đúng điều kiện này.

# 9. Đánh giá cuối cùng

## 9.1. Đánh giá theo từng tiêu chí

| Tiêu chí | Đánh giá | Căn cứ |
|---|---|---|
| Tính đúng của pipeline | **Đạt** | Tái lập BoT khớp tác giả ở 3/4 chiều trong khoảng tin cậy |
| Nguyên nhân kết quả thấp cũ | **Đã xác định** | Thiếu huấn luyện: +53 điểm khi huấn luyện |
| Mức so với mô hình cơ sở của tác giả | **Vượt** | Ghép 3 mô hình hơn SBS + thuộc tính +2,4 Rank-1, +4,5 mAP |
| Mức so với V2E về Rank-1 | **Chưa đạt** | Thấp hơn 0,7–4,0 điểm |
| Mức so với V2E về mAP | **Vượt, có điều kiện** | +3 đến +8 điểm, nhờ xếp hạng lại và ghép mô hình |
| Khả năng chạy trên drone | **Đạt** | OSNet-AIN 11 MB, Rank-1 80,1% |
| Độ tin cậy của con số | **Khá** | Có khoảng tin cậy; nhưng không có tập validation riêng |

## 9.2. Lựa chọn mô hình cho hệ thống

![Hình 9. Mô hình đề xuất cho từng vị trí trong hệ thống bàn giao.](hinh_vn03b/d2_lua_chon.png)

| Vị trí | Mô hình | Lý do |
|---|---|---|
| **Trên drone** | OSNet-AIN có huấn luyện | Nhẹ (11 MB), Rank-1 80,1%; BoT tốt hơn 3 điểm nhưng nặng gấp khoảng 10 lần |
| **Máy chủ mặt đất** | Ghép 3 mô hình + lật | Rank-1 87,7%, cao nhất của nhóm |
| **Đưa danh sách cho người duyệt** | Ghép 3 + xếp hạng lại | mAP 86,8%, người đúng nằm cao trong danh sách |

## 9.3. Kết luận

1. **Kết quả thấp trước đây không phải do nhóm làm sai.** Pipeline đã được chứng minh đúng bằng
   cách tái lập mô hình của tác giả.
2. **Nhóm đã nâng Rank-1 từ 27,1% lên 87,7%**, vượt mọi mô hình cơ sở của tác giả, và mAP vượt cả
   mô hình đề xuất V2E khi dùng xếp hạng lại.
3. **V2E vẫn đoán đúng ngay lần đầu tốt hơn nhóm 1–4 điểm.** Khoảng cách này nằm ở việc dùng thuộc
   tính và kiến trúc ViT, nhóm chưa làm.
4. **Hai kết luận cũ của ĐT2 cần thêm điều kiện "khi chưa huấn luyện tại chỗ":** lợi ích ×2 của định
   vị trước, và lợi thế của camera đặt cao.
5. **Câu hỏi quan trọng nhất chưa trả lời được:** mô hình học trên AG-ReID.v2 (quay ở Úc) còn bao
   nhiêu khi dùng ở khuôn viên Đại Nam. Cần dữ liệu pilot.

# 10. Việc tiếp theo

| # | Việc | Mục tiêu |
|---|---|---|
| 1 | Sửa slide 9, 10, 11 và báo cáo tổng kết ĐT2 | Thêm kết quả có huấn luyện và điều kiện "chưa huấn luyện tại chỗ" |
| 2 | Chạy lại VN-04 → VN-08 với mô hình đã huấn luyện | Ngưỡng bàn giao, tỉ lệ từ chối sẽ khác hẳn khi Rank-1 khoảng 80% |
| 3 | Tách 10% tập train làm validation | Chọn cấu hình không nhìn tập test, cho con số khách quan hơn |
| 4 | Thêm thuộc tính, thử backbone ViT, huấn luyện 120 epoch | Thu hẹp khoảng cách Rank-1 với V2E |
| 5 | Đánh giá trên dữ liệu pilot khuôn viên | Đo khả năng chuyển từ AG-ReID.v2 sang Đại Nam |

# Phụ lục. Tái lập

| Thành phần | Nơi lưu |
|---|---|
| Mã huấn luyện | `src/train_agreid.py` |
| Mã đánh giá và nâng cấp | `src/eval_nang_cap.py` |
| Mã vẽ hình | `src/bao_cao_vn03b.py`, `src/bao_cao_doi_chieu.py` |
| Kết quả 41 cấu hình × 4 chiều, kèm khoảng tin cậy | `predictions/VN03b-tong/ket_qua_nang_cap.csv` |
| Số của tác giả, có ghi nguồn | `reports/hinh_so_sanh/so_sanh_bai_goc.csv` |
| Nhật ký huấn luyện | `checkpoints/VN03b-*/train_log.json` |

Huấn luyện trên RTX 3060 Laptop 6 GB: OSNet-AIN 40 epoch mất khoảng 2 giờ; BoT ResNet-50 40 epoch
mất khoảng 2,2 giờ.
