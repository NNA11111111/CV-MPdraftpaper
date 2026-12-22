# MAST-PAD: chống giả mạo khuôn mặt bằng mạng siêu nhẹ

Mã nguồn huấn luyện và bộ kiểm chứng số liệu cho bản nháp bài báo MAST-PAD, Nhóm 11, môn Thị giác máy tính, Trường Đại học Bách khoa – Đại học Đà Nẵng.

> **Trạng thái (23/12/2026): đã dừng, không nộp hội nghị.** Khi kiểm lại trên đủ các lượt chạy, dữ liệu không chứng minh được MAST-PAD tốt hơn phương án đơn giản hơn. Repo giữ lại mã nguồn, số liệu gốc và các phép kiểm để dùng cho báo cáo hoặc nghiên cứu sau.

## 1. Bài toán

Hệ thống nhận diện khuôn mặt có thể bị đánh lừa bằng ảnh in hoặc video phát lại. Mạng chống giả mạo nhận một ảnh khuôn mặt và cho ra một điểm số, điểm càng cao càng giống người thật.

- **Mạng:** MiniFASNetV2, 434.434 tham số, ảnh vào 80×80, chạy được trên thiết bị nhỏ.
- **Huấn luyện trên:** CelebA-Spoof.
- **Chấm trên hai bộ khác:** LCC-FASD (theo ảnh) và CASIA-FASD (theo video), để xem mạng còn đúng khi đổi camera và ánh sáng hay không.

## 2. Các cách huấn luyện được so sánh

| Tên | Tên trong code | Khác nhau ở đâu |
|---|---|---|
| CE-only | `CE_CLEAN_FULL` | Chỉ học phân loại thật/giả |
| Clean+Aux | `C_FULL` | Thêm nhãn phụ: kiểu giả mạo, ánh sáng, thuộc tính khuôn mặt |
| WBST | `P3_SF_FULL` | Clean+Aux, thêm biến thể phổ Fourier khó nhất, σ = 1/18, không có cổng |
| Không cổng | `R7_SC_NOGATE_FULL` | Giống MAST-PAD nhưng bỏ cổng |
| **MAST-PAD** | `R7_SC_FULL` | Tạo 3 biến thể phổ, chọn biến thể khó nhất, chỉ học khi biến thể đó thật sự gây hại (cổng) |

## 3. Kết quả

### 3.1. Các cách huấn luyện gần như ngang nhau

AUC (%), trung bình ± độ lệch chuẩn của seed 100, 101, 102:

| Cách huấn luyện | LCC-FASD | CASIA-FASD (30 người trong tập test) |
|---|---:|---:|
| CE-only | 83,68 ± 0,63 | 88,25 ± 1,96 |
| Clean+Aux | 85,10 ± 0,43 | **89,70 ± 1,02** |
| WBST | **86,30 ± 1,24** | 89,56 ± 1,70 |
| MAST-PAD | 85,95 ± 0,28 | 89,49 ± 2,91 |

So với Clean+Aux, MAST-PAD chênh +0,85 điểm trên LCC (p = 0,11) và −0,21 điểm trên CASIA (p = 0,88). Cả hai đều không có ý nghĩa thống kê. Bản không cổng chạy ở bộ seed khác (100, 101, 105) nên không đặt chung bảng; so trên đúng bộ seed đó, cổng không tạo khác biệt rõ rệt (p = 0,95 trên LCC và 0,63 trên CASIA).

### 3.2. Lỗi lớn nhất nằm ở ngưỡng

Trung bình 17 lượt chạy. APCER là tỷ lệ giả mạo lọt qua, BPCER là tỷ lệ người thật bị từ chối, ACER là trung bình của hai số.

| Bộ | Cách đặt ngưỡng | APCER | BPCER | ACER |
|---|---|---:|---:|---:|
| CASIA | Giữ ngưỡng cũ | 1,4% | 61,5% | 31,5% |
| CASIA | Chỉnh bằng ảnh người thật tại chỗ | 17,0% | 23,8% | **20,4%** |
| LCC | Giữ ngưỡng cũ | 8,2% | 49,2% | 28,7% |
| LCC | Chỉnh bằng ảnh người thật tại chỗ | 23,6% | 26,9% | **25,2%** |

Chỉnh ngưỡng giảm lỗi chung ở 17/17 lượt trên cả hai bộ, nhưng giả mạo lọt qua nhiều hơn. Nơi cần an ninh cao không nên dùng cách này. Ý tưởng cũng đã có công trình gần giống ([arXiv 2205.03792](https://arxiv.org/abs/2205.03792)).

### 3.3. Học lại lớp cuối bằng 5 người: không đạt tiêu chí

Tiêu chí được khóa trước khi chạy: giảm thêm ít nhất 5 điểm ACER so với chỉnh ngưỡng, ở ít nhất 14/17 lượt, trên cả hai bộ.

| Bộ | Chỉnh ngưỡng | Học lại lớp cuối | Số lượt đạt |
|---|---:|---:|---:|
| CASIA | 21,2% | 12,7% | 13/17 |
| LCC | 26,5% | 23,2% | 4/17 |

Phân tích đầy đủ: [KET_LUAN_KIEM_CHUNG.md](kiem_chung/KET_LUAN_KIEM_CHUNG.md).

## 4. Trong repo có gì

```
training/                       notebook huấn luyện và đánh giá, chạy trên Kaggle có GPU
  20_casia_...ipynb             chấm CASIA-FASD cho Clean+Aux, WBST, MAST-PAD
  21_fullscale_CE_...ipynb      huấn luyện CE-only
  22_fullscale_R7_...ipynb      huấn luyện bản không cổng
kiem_chung/                     bộ kiểm chứng, chạy trên CPU
  artifact_goc/                 chỉ số và điểm từng video CASIA của 17 lượt chạy
  du_doan_lcc/                  điểm từng ảnh LCC của các lượt chạy
  khung_casia/                  vị trí khuôn mặt và điểm từng khung hình CASIA
  giao_thuc_kiem_chung.json     tiêu chí đã khóa trước khi chạy
  KET_LUAN_KIEM_CHUNG.md        kết luận
  *.py, ket_qua_*.txt           script và kết quả tương ứng
```

Notebook số 18, dùng để huấn luyện Clean+Aux, WBST và MAST-PAD, nằm ở [repo gốc face-auth](https://github.com/locngodev6205/face-auth/tree/b9f3dc6a5df6458d7877fc16805cc97f1b881b27/md/source_of_truth/notebooks).

### Các script chính

| Script | Trả lời câu hỏi | Cần tải thêm dữ liệu? |
|---|---|:---:|
| `kiem_chung_so_lieu.py` | Các con số in trong bản nháp có khớp nhau không? | Không |
| `thong_ke_tu_artifact.py` | Tính lại từ file gốc thì ra bao nhiêu? | Không |
| `casia_sua_loi.py` | Tách đúng người trong CASIA thì kết quả đổi thế nào? | Không |
| `hieu_chinh_nguong.py`, `chot_quy_tac.py` | Chỉnh ngưỡng giúp được bao nhiêu, cần mấy người? | Không |
| `v1_chay_lai_checkpoint.py` | Chạy lại checkpoint có ra đúng điểm cũ không? | Có |
| `kiem_chung_lop_cuoi.py`, `kiem_chung_phu.py` | Học lại lớp cuối có đạt tiêu chí không? | Có |

Các file `thu_huong_*.py`, `trich_dac_trung.py`, `hoc_lai_lop_cuoi.py`, `kiem_do_ben.py` là thử nghiệm thăm dò, không dùng để kết luận. Riêng `thu_huong_bn_soup.py` bị dừng giữa chừng nên file kết quả chưa đầy đủ.

## 5. Cách chạy

Cần Python 3.13.

```bash
pip install -r requirements.txt
cd kiem_chung
```

**Phần không cần tải dữ liệu:**

```bash
python kiem_chung_so_lieu.py
python thong_ke_tu_artifact.py
python casia_sua_loi.py
python hieu_chinh_nguong.py
python chot_quy_tac.py
```

**Phần cần ảnh và checkpoint.** Đặt dữ liệu vào thư mục `du_lieu/` ở gốc repo:

| Cần có | Lấy từ | Đặt vào |
|---|---|---|
| 17 checkpoint, 32 MB | `bash tai_checkpoint.sh` | `du_lieu/checkpoint/` |
| Ảnh CASIA-FASD, 71 MB | Kaggle [minhnh2107/casiafasd](https://www.kaggle.com/datasets/minhnh2107/casiafasd) | Giải nén vào `du_lieu/casia/` |
| LCC-FASD, 4,9 GB | Kaggle [faber24/lcc-fasd](https://www.kaggle.com/datasets/faber24/lcc-fasd) | `du_lieu/lcc_zip/lcc-fasd.zip`, không cần giải nén |
| Vị trí khuôn mặt LCC, 5 MB | Kaggle [quetv5/full-resources](https://www.kaggle.com/datasets/quetv5/full-resources), hai file trong `minifasnet_binary_crossdomain_resources_v2_lcc_pooled/bbox/` | `du_lieu/lcc_bbox/`, đổi đuôi `.json` thành `.dl` |

```bash
python trich_casia_17.py khung_casia
python cat_lcc.py
python trich_lcc_17.py 0 3
python trich_lcc_17.py 1 3
python trich_lcc_17.py 2 3
python gop_lcc.py
python kiem_chung_lop_cuoi.py casia
python kiem_chung_lop_cuoi.py lcc
```

## 6. Lưu ý khi dùng lại số liệu

- **Seed:** 17 lượt chạy có file gốc dùng seed 100, 101, 102 và 105. Bản nháp bài báo ghi seed 42, 100, 101, nhưng seed 42 không còn file gốc nên không kiểm lại được. Hãy dùng 100, 101, 102.
- **CASIA-FASD:** số thứ tự người ở tập train và test là của những người khác nhau. Notebook 20 gộp hai tập theo số thứ tự nên trộn khung hình của hai người trong 86/360 video. Dùng cách tách trong `casia_sua_loi.py`.
- **Khởi tạo:** mạng không học từ đầu mà bắt đầu từ trọng số có sẵn của Silent-Face.
- **LCC-FASD** từng được dùng khi chọn phương pháp, nên không phải tập kiểm tra hoàn toàn mới.
- **Giới hạn:** CASIA-FASD và LCC-FASD là dữ liệu cũ, không đại diện cho các kiểu tấn công hiện nay.

## 7. Nguồn và giấy phép

- Notebook, checkpoint và file kết quả gốc: [locngodev6205/face-auth](https://github.com/locngodev6205/face-auth), giấy phép MIT, commit `b9f3dc6`.
- Kiến trúc và trọng số khởi tạo: [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing).
- Công thức huấn luyện tham khảo: [light-weight-face-anti-spoofing](https://github.com/kprokofi/light-weight-face-anti-spoofing).
- Repo này **không chứa** ảnh khuôn mặt, bộ dữ liệu hay trọng số. Khi tải, hãy tuân theo điều kiện sử dụng của từng bộ.
