# Kết luận kiểm chứng "học lại lớp cuối" (23/12/2026)

**Kết quả: KHÔNG ĐẠT** tiêu chí đã khóa trong [giao_thuc_kiem_chung.json](giao_thuc_kiem_chung.json) (giảm thêm ít nhất 5 điểm ACER so với chỉnh ngưỡng, ở ít nhất 14/17 lượt, trên cả hai bộ).

| 5 người, trung bình 17 lượt | Chỉnh ngưỡng (ACER) | Học lại lớp cuối (ACER) | Số lượt giảm ≥ 5 điểm |
|---|---:|---:|---:|
| CASIA | 21,2% | 12,7% | 13/17 |
| LCC | 26,5% | 23,2% | **4/17** |

## Giả thuyết "nhãn phụ giúp học lại tốt hơn" bị bác bỏ

| Mức giảm ACER trung bình | CE-only (4 lượt) | Có nhãn phụ (13 lượt) |
|---|---:|---:|
| CASIA | 1,2 (0/4 đạt) | **10,7** (13/13 đạt) |
| LCC | **6,0** (4/4 đạt) | 2,4 (0/13 đạt) |

Hai bộ cho kết quả ngược nhau, nên không thể viết thành kết luận chung.

## Điều vẫn đúng

- Học lại lớp cuối giảm lỗi ở 17/17 lượt trên cả hai bộ, và thắng mốc "chỉnh ngưỡng có dùng ảnh giả" ở 17/17 lượt trên cả hai bộ.
- Đối chứng xáo nhãn cho ACER khoảng 50%, tức là không có rò rỉ dữ liệu rõ ràng.
- Điểm chạy lại của 17 mạng khớp file cũ của nhóm (LCC: tương quan 0,99999, lệch tối đa khoảng 0,16 logit).

## Điều bất lợi

- LCC với 1 đến 3 người: học lại lớp cuối **tệ hơn** chỉnh ngưỡng (38,2/30,1/29,5 so với 34,9/27,4/28,4).
- LCC với 5 người: người thật bị từ chối tăng từ 33,5% lên 36,3%.
- Học lại lớp cuối bằng ít mẫu là kỹ thuật đã biết; phần có thể mới chỉ là giả thuyết nhãn phụ ở trên.

## Kết quả phụ, không dùng để đổi kết luận

Nếu tham số C được chọn bằng cách bỏ từng người trong 5 người đó, mức giảm so với mốc "chỉnh ngưỡng có dùng ảnh giả" đạt 5 điểm ở 16/17 lượt (CASIA) và 14/17 lượt (LCC). Đây là phép phụ, mốc so sánh khác và chỉ có 5 lần chọn ngẫu nhiên. Đổi sang nó sau khi đã xem số là chọn số đẹp. Ngay cả ở đây, lợi thế của nhãn phụ trên LCC cũng không có (20,5% so với 19,7% của CE-only).

## Hạn chế

- Thăm dò ban đầu đã cho thấy CE-only học lại kém trên CASIA, nên mốc 14/17 gần như không thể đạt trên CASIA ngay từ lúc khóa. Tiêu chí đặt chưa khéo, nhưng LCC trượt rất xa nên kết luận không phụ thuộc vào điểm này.
- LCC development chỉ có 9 người có cả ảnh thật và giả.

File: `ket_qua_lop_cuoi_casia.txt`, `ket_qua_lop_cuoi_lcc.txt`, `ket_qua_phu_casia.txt`, `ket_qua_phu_lcc.txt`. Chạy lại: `python kiem_chung_lop_cuoi.py casia` hoặc `lcc`.
