# MAST-PAD: chống giả mạo khuôn mặt bằng mạng siêu nhẹ

Dự án huấn luyện một mạng rất nhỏ (434 nghìn tham số) để phân biệt **khuôn mặt thật** với **ảnh in, video phát lại**, rồi kiểm tra xem mạng còn đúng không khi đem sang nơi có camera và ánh sáng khác.

| | |
|---|---|
| **Lĩnh vực** | Thị giác máy tính, chống giả mạo khuôn mặt (face anti-spoofing) |
| **Mạng** | MiniFASNetV2, 434.434 tham số, ảnh vào 80×80 |
| **Dữ liệu** | Huấn luyện trên CelebA-Spoof, chấm trên LCC-FASD và CASIA-FASD |
| **Quy mô** | 5 cách huấn luyện, 17 lượt chạy |
| **Trạng thái** | Đã dừng ngày 23/12/2026, lưu lại để tham khảo |

> **Kết luận ngắn:** phương pháp MAST-PAD không tốt hơn rõ rệt so với cách huấn luyện đơn giản hơn. Vấn đề lớn nhất khi đổi môi trường là ngưỡng quyết định bị lệch, khiến hơn một nửa người thật bị từ chối.

**Mục lục:** [Bài toán](#1-bài-toán) · [Phương pháp](#2-phương-pháp) · [Kết quả](#3-kết-quả) · [Cấu trúc repo](#4-cấu-trúc-repo) · [Cách chạy](#5-cách-chạy) · [Lưu ý](#6-lưu-ý-khi-dùng-lại) · [Thuật ngữ](#7-thuật-ngữ) · [Nguồn](#8-nguồn-và-giấy-phép)

---

## 1. Bài toán

Hệ thống mở cửa hay chấm công bằng khuôn mặt có thể bị lừa bằng một tấm ảnh in hoặc video trên điện thoại. Vì vậy cần một bước kiểm tra trước khi nhận diện:

```mermaid
flowchart LR
    A[Camera] --> B[Tìm khuôn mặt]
    B --> C[Cắt và thu về 80×80]
    C --> D[MiniFASNetV2]
    D --> E{"Điểm số ≥ ngưỡng?"}
    E -- Có --> F["Người thật, cho nhận diện"]
    E -- Không --> G["Nghi giả mạo, từ chối"]
```

Khó khăn chính: mạng học ở một nơi, nhưng phải chạy ở nơi khác. Camera và ánh sáng thay đổi làm điểm số thay đổi theo.

## 2. Phương pháp

### 2.1. Ý tưởng

Ảnh giả mạo thường để lại dấu vết trong **tần số** của ảnh, ví dụ vân màn hình hay hạt mực in. Mạng dễ học vẹt một loại dấu vết rồi sai khi gặp thiết bị khác. MAST-PAD cố ý làm yếu từng dải tần số trong lúc huấn luyện, để mạng không dựa vào một dải duy nhất.

![Ba dải tần số bị làm yếu và phần ảnh thay đổi tương ứng](hinh/pho_fourier.png)

### 2.2. Các bước trong mỗi lượt học

```mermaid
flowchart TD
    A[Ảnh khuôn mặt gốc] --> B[Biến đổi Fourier]
    B --> C1[Làm yếu dải thấp]
    B --> C2[Làm yếu dải giữa]
    B --> C3[Làm yếu dải cao]
    C1 --> D[Chọn biến thể mạng dễ nhầm nhất]
    C2 --> D
    C3 --> D
    D --> E{"Cổng: có làm mạng<br>kém chắc chắn hơn ảnh gốc?"}
    E -- Có --> F[Học thêm từ biến thể này]
    E -- Không --> G[Bỏ qua biến thể]
    A --> H[Học từ ảnh gốc và nhãn phụ]
    F --> I[Cập nhật mạng]
    H --> I
```

Hàm mất mát:

$$L = 0{,}75 \cdot L_{\text{ảnh gốc}} + 0{,}25 \cdot L_{\text{biến thể}} + L_{\text{nhãn phụ}}$$

Nhãn phụ gồm kiểu giả mạo, điều kiện ánh sáng và thuộc tính khuôn mặt, có sẵn trong CelebA-Spoof. Khi chạy thật, mạng chỉ dùng phần phân loại thật/giả nên không chậm hơn.

| Thiết lập | Giá trị |
|---|---|
| Tâm ba dải tần số | 1/12, 1/4, 5/12 |
| Độ rộng dải σ | 0,10 (WBST dùng 1/18) |
| Hệ số giữ lại | Ngẫu nhiên từ 0,65 đến 0,90 |
| Tối ưu | SGD, tốc độ học 0,005, giảm 5 lần sau epoch 4 và 8 |
| Số epoch | Tối đa 12, batch 256 |
| Khởi tạo | Trọng số có sẵn của Silent-Face |

### 2.3. Năm cách huấn luyện được so sánh

| Tên | Tên trong code | Nhãn phụ | Biến thể phổ | Cổng |
|---|---|:---:|:---:|:---:|
| CE-only | `CE_CLEAN_FULL` | | | |
| Clean+Aux | `C_FULL` | ✓ | | |
| WBST | `P3_SF_FULL` | ✓ | ✓ | |
| Không cổng | `R7_SC_NOGATE_FULL` | ✓ | ✓ | |
| **MAST-PAD** | `R7_SC_FULL` | ✓ | ✓ | ✓ |

WBST và "Không cổng" khác nhau ở độ rộng dải tần số.

## 3. Kết quả

### 3.1. Các cách huấn luyện gần như ngang nhau

Mỗi chấm là một lượt chạy với seed khác nhau. Các nhóm chồng lấn nhiều, tức là đổi seed ảnh hưởng ngang với đổi phương pháp.

![AUC của từng lượt chạy theo cách huấn luyện](hinh/auc_theo_seed.png)

AUC (%), trung bình ± độ lệch chuẩn của seed 100, 101, 102:

| Cách huấn luyện | LCC-FASD | CASIA-FASD |
|---|---:|---:|
| CE-only | 83,68 ± 0,63 | 88,25 ± 1,96 |
| Clean+Aux | 85,10 ± 0,43 | **89,70 ± 1,02** |
| WBST | **86,30 ± 1,24** | 89,56 ± 1,70 |
| MAST-PAD | 85,95 ± 0,28 | 89,49 ± 2,91 |

- So với Clean+Aux, MAST-PAD chênh +0,85 điểm trên LCC (p = 0,11) và −0,21 điểm trên CASIA (p = 0,88). Cả hai đều chưa có ý nghĩa thống kê.
- Bản không cổng chạy ở seed 100, 101, 105 nên không đặt chung bảng. So trên đúng bộ seed đó, cổng không tạo khác biệt rõ (p = 0,95 trên LCC và 0,63 trên CASIA).

### 3.2. Vấn đề lớn nhất là ngưỡng

Sang nơi mới, điểm số của người thật tụt xuống nhưng ngưỡng vẫn giữ mức cũ. Hình dưới là MAST-PAD seed 101 trên CASIA-FASD:

![Phân bố điểm số người thật và giả mạo cùng hai ngưỡng](hinh/phan_bo_diem.png)

Cách sửa đơn giản: chụp ảnh vài người thật ở nơi mới, cho mạng chấm điểm, rồi đặt ngưỡng ngay trên nhóm 20% điểm thấp nhất. Trung bình 17 lượt chạy:

![Tỷ lệ lỗi trước và sau khi chỉnh ngưỡng](hinh/chinh_nguong.png)

- Lỗi chung giảm ở **17/17 lượt trên cả hai bộ**, không cần huấn luyện lại hay ảnh giả mạo.
- **Cái giá:** giả mạo lọt qua nhiều hơn, trên CASIA tăng từ 1,4% lên 17%. Nơi cần an ninh cao không nên dùng cách này.
- Ý tưởng này đã có công trình gần giống ([arXiv 2205.03792](https://arxiv.org/abs/2205.03792)).

### 3.3. Học lại lớp cuối bằng 5 người: chưa đạt tiêu chí

Nếu nơi mới có cả ảnh thật và ảnh giả của 5 người, ta có thể học lại riêng lớp cuối của mạng. Tiêu chí được khóa trước khi chạy: giảm thêm ít nhất 5 điểm lỗi so với chỉnh ngưỡng, ở ít nhất 14/17 lượt, **trên cả hai bộ**.

![Mức giảm lỗi khi học lại lớp cuối của từng lượt chạy](hinh/hoc_lai_lop_cuoi.png)

| Bộ | Lỗi khi chỉnh ngưỡng | Lỗi khi học lại lớp cuối | Số lượt đạt |
|---|---:|---:|---:|
| CASIA-FASD | 21,2% | 12,7% | 13/17 |
| LCC-FASD | 26,5% | 23,2% | 4/17 |

Nhãn phụ giúp ích trên CASIA nhưng lại kém hơn trên LCC, nên không rút ra được kết luận chung. Dùng quá ít người còn có thể phản tác dụng:

![Tỷ lệ lỗi theo số người được chụp ở nơi mới](hinh/so_nguoi.png)

Phân tích đầy đủ: [KET_LUAN_KIEM_CHUNG.md](kiem_chung/KET_LUAN_KIEM_CHUNG.md).

## 4. Cấu trúc repo

```
├── README.md
├── requirements.txt
├── hinh/                           hình trong README
├── training/                       notebook huấn luyện, chạy trên Kaggle có GPU
│   ├── 20_casia_...ipynb           chấm CASIA-FASD cho Clean+Aux, WBST, MAST-PAD
│   ├── 21_fullscale_CE_...ipynb    huấn luyện CE-only
│   └── 22_fullscale_R7_...ipynb    huấn luyện bản không cổng, có sẵn code MAST-PAD
└── kiem_chung/                     bộ kiểm chứng, chạy trên CPU
    ├── artifact_goc/               chỉ số và điểm từng video CASIA
    ├── du_doan_lcc/                điểm từng ảnh LCC
    ├── khung_casia/                vị trí khuôn mặt và điểm từng khung hình CASIA
    ├── giao_thuc_kiem_chung.json   tiêu chí đã khóa trước khi chạy
    ├── KET_LUAN_KIEM_CHUNG.md      kết luận
    ├── ket_qua_*.txt               kết quả đã lưu của từng script
    └── *.py                        script
```

| Script | Trả lời câu hỏi | Cần tải thêm? |
|---|---|:---:|
| `kiem_chung_so_lieu.py` | Các con số công bố có khớp nhau không? | Không |
| `thong_ke_tu_artifact.py` | Tính lại từ file gốc ra bao nhiêu? | Không |
| `casia_sua_loi.py` | Tách đúng người trong CASIA thì kết quả đổi thế nào? | Không |
| `hieu_chinh_nguong.py` | Chỉnh ngưỡng giúp được bao nhiêu? | Không |
| `chot_quy_tac.py` | Nên chọn mức nào, cần mấy người? | Không |
| `ve_hinh.py` | Vẽ lại toàn bộ hình trong README | Không |
| `v1_chay_lai_checkpoint.py` | Chạy lại mạng có ra đúng điểm cũ không? | Có |
| `kiem_chung_lop_cuoi.py`, `kiem_chung_phu.py` | Học lại lớp cuối có đạt tiêu chí không? | Có |

Các file `thu_huong_*.py`, `trich_dac_trung.py`, `hoc_lai_lop_cuoi.py`, `kiem_do_ben.py` là thử nghiệm thăm dò, không dùng để kết luận. Riêng `thu_huong_bn_soup.py` bị dừng giữa chừng nên kết quả chưa đầy đủ.

## 5. Cách chạy

### 5.1. Cài đặt

Cần Python 3.13.

```bash
git clone https://github.com/NNA11111111/CV-MPdraftpaper.git
cd CV-MPdraftpaper
pip install -r requirements.txt
```

### 5.2. Kiểm lại số liệu, không cần tải gì thêm

```bash
cd kiem_chung
python kiem_chung_so_lieu.py
python thong_ke_tu_artifact.py
python casia_sua_loi.py
python hieu_chinh_nguong.py
python chot_quy_tac.py
python ve_hinh.py
```

Kết quả in ra phải giống file `ket_qua_*.txt` tương ứng.

### 5.3. Chạy lại mạng trên ảnh CASIA-FASD

1. Tải bộ `casiafasd` trên Kaggle (71 MB, bản có hai thư mục `train_img` và `test_img`) và giải nén vào `du_lieu/casia/`.
2. Đặt 17 checkpoint (32 MB) vào `du_lieu/checkpoint/`. Repo không kèm trọng số. Nếu có địa chỉ lưu checkpoint, chạy:
   ```bash
   NGUON=<địa chỉ thư mục checkpoint> bash kiem_chung/tai_checkpoint.sh
   ```
3. Trích đặc trưng và kiểm chứng:
   ```bash
   cd kiem_chung
   python v1_chay_lai_checkpoint.py khung_casia
   python trich_casia_17.py khung_casia
   python kiem_chung_lop_cuoi.py casia
   python kiem_chung_phu.py casia
   ```

Phần LCC-FASD (`cat_lcc.py`, `trich_lcc_17.py`, `gop_lcc.py`) cần thêm file vị trí khuôn mặt chưa kèm trong repo, nên chưa chạy lại được từ đầu. Kết quả đã lưu ở `ket_qua_lop_cuoi_lcc.txt` và `ket_qua_phu_lcc.txt`.

### 5.4. Huấn luyện

Mở notebook trong `training/` trên Kaggle, bật GPU, gắn các bộ dữ liệu cần thiết rồi **sửa các dòng đường dẫn ở ô cấu hình đầu tiên** cho đúng tên bộ dữ liệu đã gắn. Đổi seed ở dòng `TRAIN_SEED`.

## 6. Lưu ý khi dùng lại

- **Seed:** 17 lượt chạy có file gốc dùng seed 100, 101, 102 và 105. Số liệu ghi seed 42 trong bản nháp không còn file gốc nên không kiểm lại được. Hãy dùng 100, 101, 102.
- **CASIA-FASD:** người số 1 của tập train và người số 1 của tập test là hai người khác nhau. Notebook 20 gộp hai tập theo số thứ tự nên trộn khung hình của hai người trong 86/360 video. Dùng cách tách trong `casia_sua_loi.py`.
- **LCC-FASD** từng được dùng khi chọn phương pháp, nên không phải tập kiểm tra hoàn toàn mới.
- **Dữ liệu cũ:** hai bộ này không đại diện cho mặt nạ 3D hay deepfake hiện nay.

## 7. Thuật ngữ

| Từ | Nghĩa |
|---|---|
| APCER | Tỷ lệ giả mạo lọt qua |
| BPCER | Tỷ lệ người thật bị từ chối nhầm |
| ACER | Trung bình của APCER và BPCER |
| AUC | Khả năng xếp người thật cao điểm hơn giả mạo, 100% là hoàn hảo, 50% là đoán bừa |
| Seed | Số khởi tạo ngẫu nhiên. Đổi seed thì kết quả huấn luyện thay đổi đôi chút |
| Checkpoint | File trọng số của mạng đã huấn luyện xong |

## 8. Nguồn và giấy phép

- Kiến trúc và trọng số khởi tạo: [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing).
- Công thức huấn luyện tham khảo: [light-weight-face-anti-spoofing](https://github.com/kprokofi/light-weight-face-anti-spoofing).
- Bộ dữ liệu: CelebA-Spoof, LCC-FASD, CASIA-FASD. Khi tải, hãy tuân theo điều kiện sử dụng của từng bộ.
- Notebook trong `training/` theo giấy phép MIT, xem [training/LICENSE](training/LICENSE).
- Repo **không chứa** ảnh khuôn mặt, bộ dữ liệu, trọng số mạng hay bản thảo bài báo.
