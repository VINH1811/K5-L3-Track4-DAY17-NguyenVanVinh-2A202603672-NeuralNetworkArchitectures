# Báo cáo Day 17 · Neural Network Architectures

**Học viên:** Nguyễn Văn Vinh · 2A202603672 · **Cấu hình chọn:** `cnn` / `w8-flatten-aug2` (CNN gốc + `--augment 2`)

Mọi lượt dùng `n_train = 55000`, 2 epoch. Số liệu lấy từ `results.csv`, dạng % (trung bình ± độ lệch chuẩn qua 3 seed khi có). Lưu ý: nhiều lượt chạy trong lúc máy dùng chung bị quá tải, nên `train_s` và `p95_ms` nhiễu; tôi dùng trung vị khi so thời gian.

## 1. MLP và CNN: số tham số và độ chính xác

| Model | Tham số | val_acc | test_acc |
|---|---|---|---|
| `raw_mlp` | 50890 | 95.23 ± 0.41 | 95.83 ± 0.34 |
| `cnn` `w8-flatten` | 9098 | 98.11 ± 0.15 | 98.46 ± 0.11 |

CNN ít tham số hơn khoảng 5.6 lần nhưng chính xác hơn khoảng 2.9 điểm. Lý do là **dùng chung kernel**: một kernel 3×3 được nhân với mọi ô của ảnh (`unfold` rồi nhân ma trận), nên mỗi tham số học từ hàng trăm vị trí thay vì chỉ một pixel. Mạng chỉ cần học "nét ngang", "nét cong" một lần rồi áp dụng ở mọi chỗ. MLP phải học riêng trọng số cho từng pixel, tốn tham số mà không khai thác được cấu trúc không gian.

## 2. Xáo pixel (seed 0)

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh |
|---|---|---|---|
| `raw_mlp` | 94.82 | 95.28 | +0.46 |
| `cnn` `w8-flatten` | 98.22 | 94.62 | −3.60 |

Với MLP, xáo pixel theo một hoán vị cố định chỉ là đổi thứ tự 784 đầu vào; MLP vốn không biết pixel nào kề pixel nào, nên kết quả gần như không đổi (+0.46 nằm trong độ lệch giữa các seed). CNN mất 3.60 điểm vì nó dựa vào **vị trí tương đối**: kernel 3×3 giả định các pixel trong một ô là hàng xóm. Sau khi xáo, mỗi ô 3×3 chứa các pixel ngẫu nhiên khắp ảnh, nên ưu thế về cấu trúc của CNN mất đi.

## 3. Các thay đổi ở seed 0 (Bước 3)

Ngưỡng: `val_acc` ≥ CNN gốc seed 0 (98.22) − 0.5 = **97.72**. Trong các cấu hình đạt ngưỡng, chọn `val_shift4` cao nhất.

| Model / config | Thay đổi | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---|---|---|---|---|---|
| `cnn` `w8-flatten` | gốc | 98.22 | 61.24 | 9098 | 1.193 | 34.2 | mốc |
| `cnn` `w8-flatten-aug2` | augment ±2 px | 98.02 | **90.96** | 9098 | 0.675 | 112.2 | ✅ |
| `cnn` `w8-flatten-bn` | BatchNorm | 98.16 | 63.54 | 9146 | 1.635 | 98.2 | ✅ |
| `cnn_attn` | conv + self-attention | 97.66 | 88.22 | 15306 | 1.543 | 148.4 | ❌ |
| `lstm` | đọc từng hàng | 96.84 | 50.08 | 24714 | 0.754 | 32.6 | ❌ |
| `cnn` `w8-gap` | head trung bình | 66.32 | 64.82 | 1418 | 2.179 | 99.8 | ❌ |

- **Augmentation** cho mô hình thấy chữ số lệch ngay lúc train: `val_shift4` tăng khoảng 30 điểm (61.24 → 90.96) mà `val_acc` chỉ giảm 0.20, số tham số và độ trễ không đổi. Chi phí là thời gian train (thêm một phép dịch mỗi batch).
- **BatchNorm** ổn định huấn luyện nhưng không dạy gì về vị trí, nên `val_shift4` chỉ tăng khoảng 2 điểm.
- **CNN + attention** (kiến trúc khác) chịu dịch tốt mà không cần augmentation (88.22): self-attention trên 49 vị trí rồi lấy trung bình làm nó bớt phụ thuộc vị trí tuyệt đối. Nhưng nó trượt ngưỡng 0.06 điểm, cần gần gấp đôi tham số và có độ trễ cao hơn, nên bị loại.
- **LSTM** đọc 28 hàng: dịch ngang 4 pixel làm đổi nội dung mọi hàng, nên chịu dịch kém (50.08) dù nhiều tham số gấp khoảng 2.7 lần CNN.
- **GAP** chỉ còn 1418 tham số và quên vị trí nét, nên chính xác rất thấp (66.32), nhưng gần như không bị ảnh hưởng khi dịch (66.32 → 64.82): đúng với việc lấy trung bình toàn ảnh.

## 4. Cấu hình chọn và rủi ro

**Chọn `cnn` `w8-flatten-aug2`**: một trong hai cấu hình đạt ngưỡng val, và có `val_shift4` cao nhất (90.96 so với 63.54 của BatchNorm). Chọn hoàn toàn bằng tập val; số đo test dưới đây chỉ để báo cáo.

| Qua 3 seed | CNN gốc | CNN + augment 2 |
|---|---|---|
| val_acc | 98.11 ± 0.15 | 97.93 ± 0.09 |
| val_shift4 | 60.53 ± 1.16 | 90.11 ± 0.75 |
| test_acc | 98.46 ± 0.11 | 98.51 ± 0.05 |
| shift2_acc (test) | 95.25 ± 0.71 | 97.74 ± 0.06 |
| shift4_acc (test) | 63.00 ± 1.25 | 91.09 ± 0.62 |
| params | 9098 | 9098 |
| p95_ms (trung vị) | 1.256 | 0.675 |

Kết quả nhất quán qua 3 seed: trên test, cấu hình chọn giữ nguyên độ chính xác ảnh gốc (98.51 so với 98.46, chênh nhỏ hơn độ lệch chuẩn) và tăng độ chính xác khi dịch 4 pixel thêm khoảng 28 điểm, với cùng số tham số và độ trễ.

**Rủi ro còn lại:** augmentation chỉ dạy dịch ±2 pixel theo cả hai chiều, nhưng phép thử dùng dịch 4 pixel sang phải; mô hình vẫn mất khoảng 7.4 điểm ở mức này và chưa được kiểm với xoay, co giãn, nét đậm/mảnh hay ảnh chụp thật (nền không đen, nhiễu). Khi dùng thực tế, cần đo thêm trên dữ liệu có các biến dạng đó, hoặc huấn luyện với augmentation rộng hơn.

## Bonus · Diffusion (TODO-A, D1, D2)

U-Net nhỏ (349633 tham số), 3 epoch, loss 0.1323 → 0.0422 → 0.0364. Lấy mẫu DDIM (eta = 1) cùng seed, 64 ảnh:

| Lần gọi mạng | Giây cho 64 ảnh | ms mỗi lần gọi | Ảnh |
|---|---|---|---|
| 200 | 242.77 | 1213.9 | chữ số rõ, nét mảnh |
| 20 | 3.41 | 170.7 | gần như ngang 200 |
| 5 | 0.77 | 154.1 | mờ, nhiễu, nhiều chữ khó đọc |

Thời gian sinh ảnh tỉ lệ với số lần gọi mạng (20 → 5 nhanh hơn khoảng 4.4 lần). Lượt 200 chạy đúng lúc máy quá tải nên ms mỗi lần gọi cao bất thường; với tốc độ khoảng 160 ms mỗi lần gọi như hai lượt kia, 200 lần gọi sẽ mất khoảng 32 giây. Từ 200 xuống 20 lần gọi nhanh khoảng 10 lần mà chất lượng gần giữ nguyên; xuống 5 lần thì mỗi bước phải nhảy khoảng 40 bước nhiễu, quá xa để mạng đoán chính xác, nên ảnh hỏng rõ.
