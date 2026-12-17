---
title: "BÁO CÁO PHƯƠNG PHÁP — ĐỀ TÀI CON 2: BÀN GIAO MỤC TIÊU TỪ CAMERA MẶT ĐẤT SANG DRONE"
---

**Đề tài NCKH cấp Trường 2026–2027:** *Nghiên cứu và phát triển drone có khả năng theo dõi người
thông qua mô tả bằng lời nói* · **Người thực hiện:** Nguyễn Văn Vinh · **Chủ nhiệm:** ThS. Lê Thị
Thùy Trang · Trường Đại học Đại Nam · **Cập nhật:** 17/12/2026

# 0. Tóm tắt cho người đọc

**Bài toán.** Camera mặt đất phát hiện người cần tìm. Đề tài con 2 (ĐT2) phải **giao người đó cho
drone**: drone nhìn từ trên cao phải nhận ra đúng người. Nếu không chắc, hệ thống phải **từ chối**
để drone không bám nhầm.

**Cách làm.** Huấn luyện các mô hình nhận lại người trên bộ dữ liệu công khai AG-ReID.v2, gồm ảnh
cùng một người chụp từ drone, camera giám sát và camera mặt đất. Sau đó đặt một ngưỡng tin cậy:
điểm giống nhau đủ cao thì bàn giao, ngược lại thì từ chối. Hệ thống **không dùng khuôn mặt**, chỉ
dùng ngoại hình toàn thân.

**Ba kết quả chính:**

1. **Huấn luyện trên đúng loại dữ liệu là yếu tố quyết định.** Với một mô hình nhẹ 11 MB, đủ nhỏ để
   chạy trên drone, tỉ lệ nhận đúng ngay lần đầu tăng từ 27,1% lên 80,1%.
2. **Nhóm tái lập được kết quả của tác giả bộ dữ liệu:** 83,2% so với 82,2%. Ghép 3 mô hình đạt
   87,7%, nhưng vẫn **thấp hơn mô hình tốt nhất của tác giả** (89,7%).
3. **Bàn giao có ngưỡng rất ít khi giao nhầm.** Khi hệ thống quyết định giao, 95–98% số lần là đúng
   người. Đổi lại, hệ thống từ chối 38–53% số lần, tuỳ chiều camera.

**Kết luận.** Hướng đi khả thi với mô hình nhẹ. Phần còn thiếu là kiểm chứng trên dữ liệu thật tại
Trường. Dữ liệu pilot **đã quay xong (5 phiên, 3 góc nhìn)** và đang được xử lý.

# 1. Bài toán và vị trí của ĐT2 trong hệ thống

![Hình 1. Ba đề tài con và vị trí của ĐT2. ĐT2 nhận ảnh người từ ĐT3 và quyết định có giao mục tiêu cho ĐT1 hay không.](hinh_phuong_phap/so_do_he_thong.png)

| Câu hỏi | Nội dung | Cách nghiên cứu hiện tại |
|---|---|---|
| **CH1 — Định vị** | Người đứng ở pixel nào trên camera thì ở vị trí nào trên mặt đất, sai bao nhiêu mét? | Mô phỏng; độ trôi máy quay đo trên video thật |
| **CH2 — Nhận lại** | Nhìn từ trên cao, drone có nhận ra đúng người camera mặt đất đã thấy không? | Đánh giá trên AG-ReID.v2 |
| **CH3 — Bàn giao** | Khi nào được giao, khi nào phải từ chối? | Chọn ngưỡng trên một phần dữ liệu, kiểm tra trên phần khác |

# 2. Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **Nhận lại người** (person re-identification) | Cho ảnh một người, tìm ảnh **của chính người đó** trong ảnh từ camera khác |
| **Truy vấn / kho ảnh** (query / gallery) | Truy vấn là ảnh người cần tìm (camera mặt đất). Kho ảnh là nơi tìm (ảnh từ drone) |
| **Rank-1** | Tỉ lệ truy vấn mà ảnh hệ thống xếp **hạng nhất** đúng là người cần tìm |
| **mAP** | Điểm tổng hợp xét thứ hạng của **mọi** ảnh đúng, không chỉ ảnh đầu tiên |
| **Zero-shot** | Dùng mô hình đã học ở nơi khác, **chưa học** trên dữ liệu đang đánh giá |
| **Giao thức** (protocol) | Cách chia truy vấn và kho ảnh do tác giả bộ dữ liệu quy định. Giữ nguyên thì so được với bài gốc |
| **Khoảng tin cậy 95%** | Khoảng mà con số nhiều khả năng rơi vào nếu đo lại trên bộ truy vấn khác |
| **Ghép mô hình** (ensemble) | Dùng cùng lúc nhiều mô hình rồi lấy trung bình điểm giống nhau. **Không phải mô hình mới** |
| **Xếp hạng lại** (re-ranking) | Bước xử lý sau: sắp xếp lại danh sách dựa trên quan hệ láng giềng giữa các ảnh |
| **Ngưỡng bàn giao** | Điểm giống nhau tối thiểu để được giao. Thấp hơn thì từ chối |
| **Homography** | Phép biến đổi đưa toạ độ pixel về toạ độ mét trên mặt đất, tính từ 4 điểm mốc |
| **BNNeck, triplet** | Lớp chuẩn hoá và hàm mất mát giúp mô hình học phân biệt người (chi tiết ở mục 4) |

# 3. Dữ liệu

## 3.1. Bộ dữ liệu chuẩn AG-ReID.v2

Nguyen et al., IEEE TIFS 2024. Gồm 100.502 ảnh của 1.615 danh tính, chụp bằng ba loại thiết bị:
**drone** (15–45 m), **camera giám sát** (khoảng 3 m) và **kính đeo** (khoảng 1,5 m, tương đương
camera mặt đất). Mỗi danh tính là bộ ba *người + buổi quay + độ cao*, đúng như mã của tác giả.

| Phần | Nội dung |
|---|---|
| Huấn luyện | 807 danh tính, 51.530 ảnh |
| Kiểm tra | 4 giao thức của tác giả, giữ nguyên |

| Giao thức | Chiều tìm | Số truy vấn | Số ảnh trong kho |
|---|---|---:|---:|
| `exp1` | Drone → camera giám sát | 2.356 | 6.347 |
| `exp2` | Drone → kính đeo | 2.209 | 12.912 |
| `exp4` | **Camera giám sát → drone** | 1.811 | 14.362 |
| `exp5` | **Kính đeo → drone** | 2.340 | 12.568 |

Hai chiều in đậm đúng với tình huống bàn giao: lấy ảnh mặt đất để tìm trong ảnh drone.

## 3.2. Dữ liệu pilot tại Trường (đang xử lý)

| Hạng mục | Tình trạng |
|---|---|
| Số phiên | 5 phiên: 26/10, 29/10, 04/11, 03/12 và 10/12/2026 |
| Góc nhìn | 3 góc: **drone** (rất cao), **camera tầng cao**, **mặt đất**. Ba góc tương ứng với ba thiết bị của AG-ReID.v2, nên kết quả sẽ so được theo từng chiều |
| Chia dữ liệu (dự kiến) | 3 phiên đầu để chọn ngưỡng, 2 phiên tháng 12 để kiểm tra. Chốt trước khi xem kết quả |
| Quy định dữ liệu | Video chỉ lưu và xử lý trên máy của Trường; không đưa lên kho mã; hình trong báo cáo phải che mặt |

# 4. Phương pháp nhận lại người (CH2)

![Hình 2. Quy trình đánh giá: huấn luyện trên tập train, trích đặc trưng tập kiểm tra, các bước nâng cấp, chấm điểm và đối chiếu với bài gốc.](hinh_vn03b/d1_quy_trinh.png)

## 4.1. Mốc ban đầu

Mô hình OSNet-AIN chưa học trên AG-ReID.v2 (zero-shot), dùng trọng số đã học trên ba bộ dữ liệu
nhận lại người khác (MSMT17, DukeMTMC, CUHK03).

## 4.2. Huấn luyện trên dữ liệu đích

Tác giả AG-ReID.v2 không công bố mã huấn luyện. Nhóm dựng lại theo khung **BoT** (Luo et al. 2019),
là mô hình cơ sở mà bài gốc dùng.

| Thành phần | Thiết lập |
|---|---|
| Ảnh vào | 256 × 128 |
| Tăng cường dữ liệu | Lật ngang; đệm 10 px rồi cắt ngẫu nhiên; xoá ngẫu nhiên một vùng, xác suất 0,5 |
| Lấy mẫu | Mỗi lô 16 danh tính × 4 ảnh |
| Hàm mất mát | Cross-entropy làm mịn nhãn 0,1 (học phân loại người) + triplet lề 0,3 (kéo ảnh cùng người lại gần, đẩy người khác ra xa) |
| Tối ưu | Adam, tốc độ học khởi động tuyến tính rồi giảm theo cosin, seed 20261016 |
| Phần cứng | RTX 3060 Laptop 6 GB, mỗi mô hình 1–2,2 giờ |

| Mô hình | Khởi tạo | Epoch | Kích thước | Tên trong mã |
|---|---|---:|---:|---|
| OSNet-AIN | ImageNet | 40 | 11 MB | `ain_imagenet` |
| OSNet-AIN học tiếp | Trọng số zero-shot ở 4.1 | 20 | 11 MB | `ain_tiep` |
| BoT ResNet-50 | ImageNet | 40 | 103 MB | `bot_r50` |

**BNNeck là bắt buộc với BoT.** Thiếu lớp chuẩn hoá này, hai hàm mất mát kéo ngược nhau và mô hình
không học được: độ chính xác huấn luyện đứng yên 2% suốt 7 epoch.

## 4.3. Các bước nâng cấp khi suy luận

| Bước | Cách làm | Có phải mới không |
|---|---|---|
| Lật ảnh | Lấy trung bình đặc trưng của ảnh gốc và ảnh lật ngang | Không, mẹo phổ biến |
| Ghép 3 mô hình | Trung bình điểm giống nhau của 3 mô hình ở 4.2, trọng số bằng nhau | Không, kỹ thuật phổ biến |
| Xếp hạng lại | k-reciprocal (Zhong et al. 2017), k1 = 20, k2 = 6, λ = 0,3 | Không. Bài gốc không dùng, nên báo cáo riêng |
| Lọc cùng buổi | Chỉ xét ứng viên cùng buổi quay với truy vấn | Dùng thêm thông tin thời gian mà bài gốc không dùng, nên báo cáo riêng |

## 4.4. Chấm điểm

- Rank-1 và mAP theo chuẩn Market-1501.
- Khoảng tin cậy 95% bằng bootstrap 1.000 lần trên tập truy vấn.
- So hai cách làm bằng so sánh cặp trên cùng từng truy vấn.
- "Trung bình" là trung bình cộng của 4 giao thức.

# 5. Phương pháp bàn giao (CH3)

1. **Chia theo ngày quay:** các ngày sớm là phiên 1 (đủ 50% số truy vấn), còn lại là phiên 2.
2. **Hai điều kiện:** **A** chỉ so ngoại hình; **B** so ngoại hình và chỉ xét người cùng buổi.
3. **Ca vắng mục tiêu:** xoá người đúng khỏi kho ảnh, xem hệ thống có biết từ chối không.
4. **Ca mặc giống:** đánh dấu các truy vấn có người khác cùng kiểu áo, quần, túi và màu tóc.
5. **Ngưỡng:** chọn trên phiên 1 sao cho khi vắng mục tiêu, hệ thống nhận nhầm khoảng 10% (đo được
   10,08%). Khoá ngưỡng rồi mới kiểm tra trên phiên 2.
6. **Quy tắc:** điểm cao nhất ≥ ngưỡng thì bàn giao; ngược lại thì từ chối.

# 6. Phương pháp định vị (CH1)

Mô phỏng 2.000 lần quy trình hiệu chuẩn homography bằng 4 điểm mốc, rồi đo sai số ở các điểm khác.
Các nguồn sai được thêm dần: sai số đo mốc, rung điểm chân người, độ trôi máy quay. Thử hai cách đặt
máy: chân máy 2,5 m và tầng cao 15 m. Độ trôi máy quay **đo trên video thật** của Trường (3 px sau
30 phút, 11,6 px sau 2 giờ trên khung 640 px). Các tham số khác là **giả định**. Khi có bảng điểm
mốc từ pilot, phần này sẽ được đo thật.

# 7. Kết quả

## 7.1. Nhận lại người

![Hình 3. Rank-1 và mAP trung bình 4 giao thức qua từng bước. Cột vàng dùng thêm thông tin thời gian nên báo cáo riêng.](hinh_vn03b/h3_tung_buoc.png)

**Rank-1 (%)**:

| Cấu hình | Drone→giám sát | Drone→kính | **Giám sát→drone** | **Kính→drone** | Trung bình |
|---|---:|---:|---:|---:|---:|
| OSNet-AIN zero-shot | 33,8 | 26,5 | 27,9 | 20,1 | 27,1 |
| OSNet-AIN huấn luyện (11 MB) | 79,8 | 82,4 | 78,0 | 80,0 | 80,1 |
| BoT ResNet-50 | 81,6 | 86,3 | 82,4 | 82,6 | 83,2 |
| Ghép 3 mô hình + lật ảnh | 88,0 | 89,6 | 86,6 | 86,7 | **87,7** |
| *Tác giả: BoT ResNet-50* | *80,7* | *86,1* | *79,5* | *82,7* | *82,2* |
| *Tác giả: V2E (mô hình tốt nhất)* | *88,8* | *93,6* | *87,9* | *88,6* | *89,7* |

**mAP (%)**:

| Cấu hình | Drone→giám sát | Drone→kính | **Giám sát→drone** | **Kính→drone** | Trung bình |
|---|---:|---:|---:|---:|---:|
| OSNet-AIN huấn luyện (11 MB) | 68,5 | 70,4 | 67,7 | 68,9 | 68,9 |
| BoT ResNet-50 | 72,3 | 75,2 | 72,2 | 72,3 | 73,0 |
| Ghép 3 mô hình + lật ảnh | 79,8 | 82,0 | 79,4 | 79,5 | 80,2 |
| Ghép 3 + lật + xếp hạng lại | 87,1 | 87,8 | 86,8 | 85,3 | 86,8 |
| *Tác giả: V2E* | *80,7* | *84,8* | *78,5* | *80,1* | *81,0* |

**Đọc bảng:**

- Huấn luyện trên dữ liệu đích tăng Rank-1 **53 điểm**.
- BoT của nhóm khớp BoT của tác giả: ở 3/4 chiều, số của tác giả nằm trong khoảng tin cậy của nhóm.
- Ghép mô hình và lật ảnh tăng thêm 4,5 điểm so với BoT. Phần lớn mức tăng đến từ việc ghép BoT với
  OSNet (hai kiến trúc khác nhau); mô hình thứ ba chỉ thêm 0,1 điểm.
- mAP 86,8% có xếp hạng lại **không được đem so với V2E**: chỉ riêng xếp hạng lại đã đưa mAP của một
  mô hình 11 MB lên 81,9%, ngang V2E.

## 7.2. Nhận định đổi chiều sau khi huấn luyện

![Hình 4. Rank-1 chiều giám sát → drone trước và sau khi chỉ xét người cùng buổi, với bốn mô hình.](hinh_vn03b/h4_cung_buoi.png)

| Nhận định | Mô hình chưa huấn luyện | Mô hình đã huấn luyện |
|---|---|---|
| Biết trước buổi quay giúp được bao nhiêu (giám sát → drone) | +22,2 điểm (27,9 → 50,2) | +5,0 điểm với bộ ghép 3 (86,4 → 91,3) |
| Chiều nào dễ hơn | Drone → giám sát (33,8 so với 26,5) | Drone → kính (82,4 so với 79,8) |
| Ảnh hưởng của độ cao bay (OSNet, trung bình) | — | Thấp 81,9 · vừa 79,7 · cao 78,5 |

## 7.3. Bàn giao (phiên 2, ngưỡng chốt trên phiên 1)

Dùng OSNet-AIN đã huấn luyện, mô hình 11 MB phù hợp chạy trên drone:

| Chiều (số truy vấn) | Điều kiện | Giao đúng | Giao sai | Từ chối | Đúng trong số lần giao | Nhận nhầm khi vắng |
|---|---|---:|---:|---:|---:|---:|
| Giám sát → drone (849) | A: ngoại hình | 56,4% | 1,9% | 41,7% | 96,8% | 6,4% |
| Giám sát → drone (849) | B: + cùng buổi | **60,8%** | 1,3% | 37,9% | **97,9%** | 6,6% |
| Kính → drone (1.121) | A | 44,5% | 2,1% | 53,3% | 95,4% | 6,2% |
| Kính → drone (1.121) | B | 46,7% | 1,2% | 52,1% | 97,4% | 4,3% |

So với mô hình chưa huấn luyện, ở chiều giám sát → drone, điều kiện B: tỉ lệ giao đúng tăng từ 24,6%
lên 60,8%, độ đúng trong số lần giao tăng từ 83,3% lên 97,9%.

# 8. Đóng góp và kết luận

## 8.1. Cái gì là đóng góp, cái gì không

| Nội dung | Loại |
|---|---|
| Tái lập độc lập mô hình cơ sở BoT của AG-ReID.v2, công khai mã và nhật ký huấn luyện (tác giả không công bố mã huấn luyện) | **Đóng góp: tái lập** |
| Phát hiện hai nhận định thiết kế **đổi chiều** sau khi huấn luyện (mục 7.2): kết luận rút ra từ mô hình chưa huấn luyện có thể sai khi triển khai | **Đóng góp: phân tích** |
| Chỉ ra rằng so sánh mAP phải ghi rõ có xếp hạng lại hay không | **Đóng góp: cách đánh giá** |
| Quy trình bàn giao có ngưỡng chọn trên phiên trước, kiểm tra trên phiên sau, có ca vắng mục tiêu | **Đóng góp: thiết kế hệ thống** |
| Ghép 3 mô hình, lật ảnh, xếp hạng lại | **Không phải đóng góp mới:** kỹ thuật có sẵn |
| Rank-1 87,7% | **Không vượt** mô hình tốt nhất của tác giả (89,7%) |

## 8.2. Kết luận

1. Với dữ liệu chuẩn, **một mô hình nhẹ 11 MB** đã đủ cho bài toán bàn giao: khi quyết định giao thì
   đúng 95–98%. Cái giá là từ chối 38–53% số lần, tuỳ chiều camera.
2. **Huấn luyện trên dữ liệu giống nơi triển khai** quan trọng hơn mọi kỹ thuật nâng cấp khác.
3. Các kết luận thiết kế phải được kiểm tra lại **sau khi** huấn luyện. Kiểm tra trên mô hình chưa
   huấn luyện có thể cho kết luận ngược.

## 8.3. Giới hạn

- Kết quả nhận lại và bàn giao hiện **chỉ trên AG-ReID.v2** (quay ở Úc); định vị **chỉ là mô phỏng**.
- AG-ReID.v2 không có tập kiểm định riêng, nên cấu hình "tốt nhất" được chọn trên tập kiểm tra và có
  phần lạc quan. Ngưỡng bàn giao thì được chọn đúng cách, trên phiên 1.
- Mỗi mô hình mới huấn luyện **một lần** (một seed).
- So sánh với tác giả chưa ngang hàng: 3 mô hình so với 1; có thêm xếp hạng lại.

## 8.4. Việc tiếp theo

| Việc | Mục đích |
|---|---|
| Xử lý dữ liệu pilot 5 phiên: theo vết, gán mã người, chia phiên | Có dữ liệu thật tại Trường |
| Chạy lại nhận lại người và bàn giao trên pilot, **giữ nguyên ngưỡng** | Trả lời câu hỏi chính: mô hình học ở Úc còn hiệu quả bao nhiêu ở Đại Nam |
| Đo sai số định vị thật từ điểm mốc pilot | Thay mô phỏng ở CH1 |
| Tách tập kiểm định, chạy 3 seed | Kết quả chặt chẽ hơn để viết bài báo |

# 9. Tái lập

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
`checkpoints/VN03b-*/train_log.json`. Thành phần bộ ghép kiểm tra lại được bằng
`src/xac_minh_ghep.py`, không cần GPU.

**Bảng tra mã nhiệm vụ** (dùng trong các báo cáo khác của kho):

| Mã | Nội dung |
|---|---|
| VN-03 | Mốc ban đầu (zero-shot) |
| VN-03b | Huấn luyện, ghép mô hình, xếp hạng lại |
| VN-04 | Phân tích lỗi theo độ cao và buổi quay |
| VN-06 | Mô phỏng định vị |
| VN-07, VN-08 | Chọn ngưỡng trên phiên 1, kiểm tra bàn giao trên phiên 2 |
| M9 | Danh sách mục tiêu bàn giao giao cho ĐT1 |

# Tài liệu tham khảo

1. H. Nguyen et al., "AG-ReID.v2: Bridging Aerial and Ground Views for Person Re-identification,"
   *IEEE Trans. Information Forensics and Security*, vol. 19, pp. 2896–2908, 2024.
2. H. Luo et al., "Bag of Tricks and a Strong Baseline for Deep Person Re-identification," *CVPR
   Workshops*, 2019.
3. K. Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification," *ICCV*, 2019.
4. Z. Zhong et al., "Re-ranking Person Re-identification with k-reciprocal Encoding," *CVPR*, 2017.
