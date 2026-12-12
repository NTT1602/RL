# Kết quả vòng 5 + vòng 6 (chạy qua đêm 07→08/12)

Thiết kế và dự đoán: [ROUND6.md](ROUND6.md). Số liệu thô: `round5/runs/eval_strong.json`, `round6/runs/eval_strong.json`.

**Giao thức đánh giá.** Mỗi checkpoint đấu 20 ván với từng đối thủ, seed 64M. Điểm là S_B trung bình, cột base chỉ để báo cáo. Riêng việc chọn checkpoint dùng seed 65M, gồm teacher, commander, crescent và lanchester.

**Các nhóm đối thủ.**
- *dễ3* = teacher, aggr, zone.
- *mạnh3* = commander, crescent, lanchester. Đây là các đối thủ có trong league lúc train.
- *ngoài2* = hedgehog, zoneeco. Hai đối thủ này không bao giờ xuất hiện lúc train.
- *tổng8* = trung bình của 8 đối thủ trên.

**Lưu ý về số mẫu.** Mỗi cấu hình chỉ có 2 seed và hai seed thường khác nhau rất xa. Vì vậy mọi kết luận dưới đây đều yếu.

## Các cấu hình

- **Vòng 5** (180 phút, không bắt chước).
  - strong_gated: mở league mạnh khi đủ điều kiện.
  - strong60: dùng league mạnh từ phút 60.
  - strong_early: dùng league mạnh ngay từ đầu.
- **Vòng 6** (120 phút). Cả ba cấu hình đều bắt đầu bằng 8 phút DAgger bắt chước lanchester, sau đó 5 vòng chỉ làm nóng critic, rồi PPO với league mạnh ngay từ đầu.
  - bc_lanchester: không có thêm số hạng nào.
  - ks_lanchester: thêm kickstarting (CE tới teacher, trọng số giảm từ 0,73 về 0 ở phút 30).
  - ks_soft: như ks_lanchester nhưng làm mượt nhãn 0,3.

## tổng8 theo thời gian (seed 1 / seed 2)

| cấu hình | 10 ph | 30 ph | 60 ph | 90 ph | 120 ph | 150 ph | 180 ph |
|---|---|---|---|---|---|---|---|
| strong_gated | – | 0,08 / 0,14 | 0,15 / 0,27 | 0,16 / 0,17 | 0,65 / 0,14 | 0,73 / 0,67 | 0,70 / 0,76 |
| strong60 | – | 0,11 / 0,13 | 0,17 / 0,32 | 0,10 / 0,20 | 0,23 / 0,07 | 0,72 / 0,53 | 0,84 / 0,50 |
| strong_early | – | 0,03 / 0,05 | 0,06 / 0,06 | 0,17 / 0,16 | 0,80 / 0,08 | 0,72 / 0,65 | 0,78 / 0,70 |
| bc_lanchester | 0,08 / 0,11 | 0,24 / 0,06 | 0,12 / 0,19 | 0,61 / 0,62 | **0,94** / 0,60 | – | – |
| ks_lanchester | 0,11 / 0,07 | 0,25 / 0,11 | 0,07 / 0,09 | 0,27 / 0,35 | 0,79 / 0,40 | – | – |
| ks_soft | 0,04 / 0,04 | 0,09 / 0,04 | 0,06 / 0,18 | 0,35 / 0,22 | 0,39 / 0,75 | – | – |

### Hai nhóm đối thủ ở phút 120

Dòng in đậm là checkpoint tốt nhất từ trước đến nay.

| cấu hình | mạnh3 | ngoài2 (hedgehog, zoneeco) |
|---|---|---|
| bc_lanchester_s1 | **0,94** | **0,91** (hedgehog 0,93) |
| bc_lanchester_s2 | 0,53 | 0,43 |
| ks_lanchester_s1 | 0,89 | 0,47 (hedgehog 0,07) |
| ks_soft_s2 | 0,73 | 0,52 |
| tốt nhất vòng 5 (phút 180) | 0,90 (strong60_s1) | 0,64 (strong60_s1) |

## Kết luận

1. **Ước tính "bắt chước giúp bỏ qua giai đoạn khởi đầu lạnh" sai.**
   - Ở phút 10, cả 6 run vẫn thua gần như tất cả đối thủ (tổng8 từ 0,04 đến 0,11), kể cả teacher (aggressive) và chính lanchester.
   - Lúc thu dữ liệu DAgger, tỉ lệ trùng hành động với teacher lên 85–95%. Nhưng khi teacher lái ít dần (beta giảm), term40 rơi từ 0,94 xuống 0,4–0,7.
   - Như vậy chỉ cần lệch 5–15% mỗi bước là sai số cộng dồn trong cả ván. Policy bắt chước tự chơi một mình thì không giữ được đội hình như lanchester.
   - Phần "Chẩn đoán" bên dưới xác nhận lỗi nằm ở chính bước bắt chước. PPO không làm hỏng policy.
2. **Bước nhảy pha vẫn xảy ra, có thể sớm hơn khoảng 30 phút.**
   - Ở vòng 5, bước nhảy rơi vào khoảng 90–150 phút. Ở vòng 6, 5/6 run nhảy trong khoảng 90–120 phút. Run thứ sáu (ks_soft_s1) đến phút 120 vẫn chưa nhảy hẳn.
   - Ở phút 120, trung bình tổng8 của vòng 6 là 0,65, của vòng 5 là 0,44. Chênh lệch giữa các seed lại lớn hơn mức cải thiện này, nên chưa đủ để khẳng định.
3. **bc_lanchester (chỉ bắt chước, không kickstarting) là cấu hình tốt nhất.**
   - Seed 1 cho checkpoint mạnh nhất từ trước đến nay: thắng mọi heuristic từ 0,89 trở lên, và là lần đầu thắng hedgehog (0,93).
   - Seed 2 chỉ đạt 0,60.
   - Kickstarting không giúp thêm, và ks_soft còn chậm hơn.
4. **Base.** Mọi checkpoint cuối của vòng 6 thắng base từ 0,83 đến 0,93. Con số này chỉ để báo cáo, không dùng để chọn checkpoint.

## Chẩn đoán: bước bắt chước hỏng hay PPO làm hỏng?

Script `diag/eval_postbc.py` đánh giá checkpoint lưu ngay sau DAgger (ckpt_08.x), trước khi actor được PPO cập nhật lần nào. Mỗi cặp đấu 20 ván, seed 64M.

| người chơi (đỏ) | gặp teacher | gặp lanchester | gặp commander |
|---|---|---|---|
| chính heuristic lanchester | 0,90 | 0,44 | 0,48 |
| BC sau 8 phút, bc_lanchester (s1/s2) | 0,08 / 0,21 | 0,07 / 0,07 | 0,07 / 0,07 |
| BC sau 8 phút, ks_lanchester (s1/s2) | 0,19 / 0,07 | 0,07 / 0,06 | 0,07 / 0,06 |
| BC sau 8 phút, ks_soft (s1/s2) | 0,05 / 0,05 | 0,04 / 0,04 | 0,04 / 0,04 |

Ba checkpoint 08.2, 08.7 và 10.1 cho điểm giống hệt nhau. Lý do là 5 vòng làm nóng critic không chạm vào actor, đúng như thiết kế.

Như vậy **chính policy bắt chước đã yếu**, PPO không làm hỏng nó. Nó chỉ đạt khoảng 0,07, trong khi teacher lanchester đạt 0,44–0,90.

Nguyên nhân có khả năng nhất là sai số cộng dồn. Policy khớp với teacher ở 85–95% các bước, nhưng trên 81 agent × hàng trăm bước thì chừng đó lỗi đủ phá đội hình. Tám phút với khoảng 10 nghìn env-step DAgger là quá ít dữ liệu.

**Hệ quả.** Phần lợi thế ở phút 120 (nếu có thật) không đến từ "khởi đầu ngang teacher". Nó có thể đến từ critic đã được làm nóng, hoặc từ một tiên nghiệm hành vi mà điểm số chưa phản ánh.

**Muốn kiểm tra thì cần:**
- DAgger lâu hơn (30 phút trở lên), dùng beta cuối bằng 0;
- dùng mạng lớn hơn;
- hoặc có một cấu hình đối chứng: "critic warm-up + league mạnh từ đầu, không BC".

## Kiểm tra các dự đoán trong ROUND6.md

| dự đoán | kết quả |
|---|---|
| Ở phút 10, BC thắng teacher > 0,8 và thắng các đối thủ mạnh > 0,3 | **Sai.** Teacher chỉ 0,05–0,21, đối thủ mạnh khoảng 0,06 |
| bc_lanchester tụt lúc đầu rồi hồi phục | Đúng một phần: tụt sâu ở phút 30–60, hồi phục ở phút 90–120 |
| ks_soft giữ entropy cao hơn | Đúng (khoảng 1,3–1,5 so với 0,4–0,6 của ks_lanchester trong 30 phút đầu), nhưng không cải thiện được kết quả |
| Rủi ro dừng ở mức của teacher | Không xảy ra: các run tốt vượt xa lanchester |
