# DRONE-DATN — Bàn giao mục tiêu từ camera mặt đất sang drone

Mã nguồn, kết quả đánh giá và báo cáo của **Đề tài con 2 (ĐT2)** thuộc đề tài NCKH cấp Trường
2026–2027 *"Nghiên cứu và phát triển drone có khả năng theo dõi người thông qua mô tả bằng lời nói"*,
Trường Đại học Đại Nam.

- **Người thực hiện:** Nguyễn Văn Vinh
- **Chủ nhiệm đề tài:** ThS. Lê Thị Thùy Trang

**Đọc trước:** [Báo cáo phương pháp](reports/BaoCao_PhuongPhap_DT2.pdf) ([bản Markdown](reports/BaoCao_PhuongPhap_DT2.md)).

## Cấu trúc theo đề tài con

Kho này chứa mã của cả nhóm. Mỗi đề tài con nằm trong thư mục riêng, có README và môi trường
Python riêng. **Không cài chung một môi trường** vì các đề tài ghim phiên bản torch khác nhau.

| Thư mục | Đề tài con | Phụ trách | Nội dung |
|---|---|---|---|
| Thư mục gốc (`src/`, `reports/`, …) | **ĐT2** — bàn giao mục tiêu camera mặt đất sang drone | Nguyễn Văn Vinh | Tài liệu này |
| `dt1_follow/` | **ĐT1** — drone bám theo người (PX4 + Gazebo) | Việt | Mã điều khiển và mô phỏng đang ở nhánh `dt1`, chờ merge. Trên `main` hiện mới có gói phát hiện, cắt ảnh người M3 (`dt1_follow/packages/`) |
| `dt3_retrieval/` | **ĐT3** — tìm người theo mô tả tiếng Việt | Lương | M-CLIP/OpenCLIP, kiểm thử, pipeline pilot |

**Giao tiếp giữa các đề tài:** ĐT3 tìm người theo mô tả. ĐT2 nhận lại người đó từ góc nhìn drone và
quyết định có bàn giao hay không (`handoff_M9/`). ĐT1 nhận mục tiêu và điều khiển drone bám theo.

**Quy tắc dữ liệu chung:** không commit ảnh, video, khung hình hay ảnh cắt người trong khuôn viên
trường vào bất kỳ thư mục nào, kể cả `data/splits/`. Kho này để công khai.

## Bài toán

Camera mặt đất phát hiện người cần tìm, rồi giao người đó cho drone bám theo. Muốn giao được phải
trả lời ba câu hỏi:

| Câu hỏi | Nội dung |
|---|---|
| **CH1 — Định vị** | Người ở pixel nào trên camera thì đứng ở đâu trên mặt đất? |
| **CH2 — Nhận lại** | Nhìn từ trên cao, drone có nhận ra đúng người không? |
| **CH3 — Bàn giao** | Khi nào được giao, khi nào phải từ chối để không bám nhầm? |

Hệ thống **không dùng nhận diện khuôn mặt** hay đặc trưng sinh trắc. Mọi kết quả hiện tại đo trên
bộ dữ liệu công khai **AG-ReID.v2** hoặc bằng **mô phỏng**. Pilot thực địa chưa quay.

## Kết quả chính

**Nhận lại người trên AG-ReID.v2.** Trung bình 4 protocol gốc của tác giả, cùng điều kiện với bài
gốc:

| Cấu hình | Rank-1 | mAP |
|---|---:|---:|
| OSNet-AIN chưa huấn luyện trên AG-ReID.v2 | 27,1 | 17,7 |
| OSNet-AIN huấn luyện (11 MB, dùng cho drone) | 80,1 | 68,9 |
| BoT ResNet-50 tái lập (tác giả công bố: 82,2 / 72,4) | 83,2 | 73,0 |
| **Ghép 3 mô hình + lật ảnh** | **87,7** | 80,2 |
| Ghép 3 + lật + xếp hạng lại | 86,6 | **86,8** |
| *V2E — mô hình của tác giả bộ dữ liệu* | *89,7* | *81,0* |

Bộ ghép 3 mô hình gồm `ain_imagenet` + `ain_tiep` + `bot_r50`: hai OSNet-AIN và một BoT ResNet-50.
Thành phần này được xác minh bằng [`src/xac_minh_ghep.py`](src/xac_minh_ghep.py).

**Lưu ý khi so sánh:** bộ ghép dùng 3 mô hình, còn các mô hình của tác giả là mô hình đơn. Xếp hạng
lại là bước bài gốc không dùng.

**Bàn giao, phiên 2, chiều CCTV → UAV.** Dùng OSNet-AIN đã huấn luyện, ngưỡng chốt trên phiên 1:

| Điều kiện | Bàn giao đúng | Bàn giao sai | Đúng trong số lần giao |
|---|---:|---:|---:|
| A: chỉ so ngoại hình | 56,4% | 1,9% | 96,8% |
| B: ngoại hình + cùng buổi | 60,8% | 1,3% | 97,9% |

## Cấu trúc

```text
├── reports/                 # báo cáo (md/pdf/docx) và hình
│   ├── BaoCao_PhuongPhap_DT2.*      # báo cáo phương pháp — đọc trước
│   ├── VN03b_tai_lap_va_nang_cap.*  # huấn luyện, ghép mô hình, xếp hạng lại
│   ├── VN03b_doi_chieu_tac_gia.*    # đối chiếu với bài gốc
│   ├── VN03*, VN04*, VN06-08*       # mốc ban đầu, phân tích lỗi, mô phỏng pilot
│   └── tong_ket/                    # báo cáo tổng kết ĐT2
├── src/                     # mã nguồn (xem bảng dưới)
├── predictions/<run_id>/    # kết quả từng query, CSV kết quả kèm khoảng tin cậy
├── metrics/                 # bảng chỉ số theo mẫu chung của nhóm
├── checkpoints/             # SHA256 trọng số và nhật ký huấn luyện (không có trọng số)
├── configs/, env/           # cấu hình từng lần chạy, môi trường (thư viện, GPU, driver)
├── handoff_M9/              # danh sách mục tiêu xác minh giao cho ĐT1
└── data/README.md           # cách tải AG-ReID.v2
```

| Script | Nhiệm vụ | Cần GPU |
|---|---|---|
| `eval_agreid.py` | VN-03: mốc ban đầu, chấm Rank-1/mAP, bootstrap | Có |
| `train_agreid.py` | VN-03b: huấn luyện OSNet-AIN và BoT ResNet-50 | Có |
| `eval_nang_cap.py` | VN-03b: lật ảnh, ghép mô hình, xếp hạng lại, lọc cùng buổi | Có |
| `xac_minh_ghep.py` | Xác minh thành phần bộ ghép từ đặc trưng đã lưu | Không |
| `do_cao_mo_hinh_moi.py` | Rank-1 theo độ cao bay | Không |
| `vn04_phan_tich_loi.py` | VN-04: phân tích lỗi | Không |
| `vn06_mo_phong_dinh_vi.py` | VN-06: mô phỏng sai số định vị | Không |
| `vn07_vn08_ban_giao.py` | VN-07/08: chọn ngưỡng và kiểm tra bàn giao | Có |
| `so_sanh_bai_goc.py`, `bao_cao_*.py`, `hinh_dt2_hien_tai.py` | Bảng và hình cho báo cáo | Không |
| `ghi_moi_truong.py` | Ghi môi trường, băm checkpoint | Không |

## Cài đặt và chạy

```bash
conda create -n dt2 python=3.12 -y && conda activate dt2
pip install -r requirements.txt
```

Lần chạy tham chiếu dùng RTX 3060 Laptop 6 GB, torch 2.7.1+cu118, Python 3.12. Tải dữ liệu theo
[data/README.md](data/README.md). Lệnh huấn luyện và đánh giá đầy đủ nằm ở mục 8 của
[báo cáo phương pháp](reports/BaoCao_PhuongPhap_DT2.md#8-tái-lập).

Kiểm tra lại số liệu mà không cần GPU, ví dụ tính lại Rank-1 theo độ cao từ kết quả từng query:

```bash
AGREID=<thư mục AG-ReID.v2> python src/do_cao_mo_hinh_moi.py
```

## Những gì không có trong kho

| Không có | Lý do | Cách có lại |
|---|---|---|
| Ảnh AG-ReID.v2 | Dữ liệu của tác giả | Tải theo `data/README.md` |
| Trọng số mô hình (`*.pth`) | Dung lượng lớn | Huấn luyện lại bằng `train_agreid.py`; đối chiếu `checkpoints/SHA256SUMS` |
| Đặc trưng trích xuất (`dac_trung/`, khoảng 870 MB) | Dung lượng lớn | Tự sinh lại khi chạy `eval_nang_cap.py` |
| Video và ảnh trong khuôn viên trường | Ảnh người thật, chỉ xử lý trong hệ thống của trường | Không công bố |

## Trích dẫn dữ liệu

H. Nguyen et al., "AG-ReID.v2: Bridging Aerial and Ground Views for Person Re-identification,"
*IEEE Transactions on Information Forensics and Security*, vol. 19, pp. 2896–2908, 2024.
