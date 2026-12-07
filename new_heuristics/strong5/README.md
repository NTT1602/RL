# 5 heuristic mạnh và MAT-Dec hiện tại đấu với chúng

5 mode mới nằm trong `HeuristicPolicy` của [../../bz_league.py](../../bz_league.py): `commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`.
- Cả 5 chỉ dùng quan sát cục bộ 13×13 của từng quân, nên chạy được ngay trong kit, không cần state toàn cục.
- Mặc định chọn mục tiêu `highest` và bật `focus` (dồn đòn chính xác).
- League: `make_strong_league()` gồm commander, crescent, lanchester (mỗi cái ở noise 0.3, 0.1 và 0), cộng aggressive, zone và Random.
  - hedgehog và zoneeco **giữ riêng để đánh giá**, trừ khi gọi với `heldout=True`.
  - Đã có trong `MODES`, nên `self_test()` kiểm tra cả hành động hợp lệ của chúng.

## Mỗi heuristic làm gì

Mô tả chi tiết ở docstring của `_strong()` và `_focus_attack()`.

**Focus fire, dùng chung cho cả 5.** Đây là phần cốt lõi, lấy từ ý tưởng Commander, và không cần liên lạc giữa các quân.
- Mỗi quân đứng cạnh địch E xếp các đồng đội quanh E theo một thứ tự ô cố định, cả đội dùng chung thứ tự này.
- Quân đó chỉ đánh E nếu số đồng đội đứng trước nó trong thứ tự ít hơn k(E) = ⌈HP/0.2⌉, tức số đòn cần để hạ E. Nhờ vậy E nhận vừa đủ đòn, không phí đòn.
- Ưu tiên địch hạ được ngay trong bước này, rẻ nhất trước.
- Quân nào thừa ở mọi mục tiêu thì đánh con khỏe nhất.

**Phần di chuyển:**
- **commander:** quân rảnh đi tới địch đang có ít đồng đội vây nhất.
- **crescent:** trước khi giao chiến, cả đội đi thành một hàng ngang. Quân vượt lên trước đồng đội quá 2 cột thì đứng chờ, quân khác lấp vào hàng thưa. Khi đã giao chiến, hai đầu hàng vòng sang cánh địch, còn trung tâm không chạy vượt hàng.
- **lanchester:** không bước vào ô kề từ 2 địch trở lên nếu ở đó ta không có ít nhất 2 đồng đội kề. Mỗi địch kề ô đích nhiều hơn số đồng đội kề ô đó thì bị tính thêm chi phí.
- **hedgehog:** đứng thành cụm cách địch 2–3 ô, không tự bước vào ô kề địch. Chỉ tấn công khi ở chỗ mình đông hơn rõ rệt: số đồng đội nhìn thấy cộng 1 ≥ 1.5 × số địch nhìn thấy.
- **zoneeco:** giữ mép trước của ô xanh nằm giữa hai đội. Quân bị thương chỉ về ô xanh hồi máu khi không có địch trong tầm nhìn. Tránh ô đỏ.

**Khác so với thiết kế ban đầu:**
1. **Không dùng state toàn cục.** Policy của league chỉ nhận quan sát, nên Hedgehog không thể đếm tổng số quân hay số bước. Nút chuyển sang tấn công được thay bằng điều kiện "đông hơn tại chỗ".
2. **Bỏ rút lui khi đang giao chiến** (`last_stand_hp=-1`). Khi chỉnh, rút lui làm lanchester và zoneeco thua teacher 100% ở cả hai bên: quân rút thì không đánh nên mất sát thương. Nút này vẫn còn nếu muốn thử lại.

**Chỉnh tham số** ([tune.py](tune.py), [results/tune.json](results/tune.json)):
- Chỉ đấu với teacher, tức aggressive chọn mục tiêu `highest`. Không dùng base.
- Seed 63_000_000 + k.
- Phát hiện chính: **focus fire là thứ làm heuristic mạnh**.
  - lanchester bỏ focus thì khi cầm đỏ gặp teacher chỉ thắng 10%; có focus thì thắng 100%.
  - crescent cầm đỏ: 85% không focus, 100% có focus.

## Đánh giá

[evaluate.py](evaluate.py), số liệu ở [results/eval.json](results/eval.json).
- Mỗi cặp 20 ván, seed 64_000_000 + k, khác với seed dùng để chỉnh.
- Mọi bên đỏ gặp đúng cùng các ván.

### A. Vòng tròn giữa các heuristic (tỉ lệ thắng của bên đỏ)

| đỏ \ xanh | teacher | zone | commander | crescent | lanchester | hedgehog | zoneeco |
|---|---|---|---|---|---|---|---|
| teacher | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.30 |
| zone | 0.00 | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 |
| commander | 0.95 | 0.90 | 0.00 | 0.00 | 0.00 | 0.05 | 0.65 |
| crescent | **1.00** | **1.00** | 0.65 | 0.20 | 0.05 | 0.75 | 0.85 |
| lanchester | 0.95 | 0.95 | 0.45 | 0.10 | 0.35 | 0.95 | 0.90 |
| hedgehog | 1.00 | 1.00 | 0.20 | 0.00 | 0.00 | 0.15 | 0.70 |
| zoneeco | 0.45 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- **Xếp hạng theo sức mạnh khi cầm xanh** (trung bình tỉ lệ thắng trước 6 đối thủ còn lại): lanchester 0.99, crescent 0.97, commander 0.75, hedgehog 0.70, zoneeco 0.42, teacher 0.28, zone 0.28.
- **crescent và lanchester mạnh nhất.** Cầm đỏ, tức bên bất lợi, chúng vẫn thắng teacher 95–100%. Trước đây teacher đấu chính nó thì bên đỏ thắng 0%.
- **zoneeco yếu nhất trong 5**, nhưng vẫn hơn teacher. Đúng như dự đoán độ tin thấp ở bản thiết kế.

### B. MAT-Dec (vòng 4) cầm đỏ: tỉ lệ thắng trước từng heuristic cầm xanh

| MAT-Dec | teacher | zone | commander | crescent | lanchester | hedgehog | zoneeco |
|---|---|---|---|---|---|---|---|
| baseline, phút 60 (4 seed) | 0.53 | 0.45 | **0.00** | **0.00** | **0.00** | 0.01 | 0.15 |
| baseline, phút 180 (4) | 0.54 | 0.54 | 0.00 | 0.00 | 0.00 | 0.00 | 0.16 |
| lr_anneal, phút 180 (2) | 0.62 | 0.70 | 0.00 | 0.00 | 0.00 | 0.12 | 0.05 |
| big_actor, phút 180 (2) | 0.82 | 0.93 | 0.03 | 0.00 | 0.00 | 0.08 | 0.28 |
| **late_mixed60, phút 180 (2)** | 0.93 | 0.95 | **0.30** | **0.15** | **0.20** | 0.62 | 0.68 |
| late_self60, phút 180 (2) | 0.33 | 0.35 | 0.05 | 0.00 | 0.05 | 0.05 | 0.28 |

Theo từng seed, late_mixed60_s2 tốt nhất: commander 0.55, crescent 0.15, lanchester 0.35, hedgehog 0.95, zoneeco 0.80. Seed s1 chỉ được 0.05–0.30 trước 4 heuristic mới đầu (commander, crescent, lanchester, hedgehog); trước zoneeco được 0.55.

**Kết luận:**
1. **MAT-Dec ở ngân sách 60 phút thua sạch 3 heuristic mạnh nhất:** 0/20 ván trước mỗi cái, ở cả 4 seed. Thắng base không nói lên gì: base yếu hơn cả teacher.
2. **Ngay cả run tốt nhất (late_mixed60, 180 phút) cũng kém heuristic mạnh khi ngồi cùng ghế đỏ.**
   - Gặp commander: crescent cầm đỏ thắng 0.65, lanchester 0.45, late_mixed60 trung bình 0.30.
   - Gặp lanchester: crescent cầm đỏ chỉ thắng 0.05, late_mixed60 trung bình 0.20. Đây là chỗ duy nhất trong bảng mà RL hơn heuristic tốt nhất.
3. **Thứ RL còn thiếu chính là thứ làm heuristic mạnh: dồn đòn có phối hợp.**
   - Khi gặp commander, lanchester hay crescent, late_mixed60 mất 95–100% quân.
   - Actor hiện tại quyết định độc lập cho từng quân, chỉ dựa trên ô nhìn 13×13. Muốn dồn đòn kiểu này, nó phải tự học được một quy ước chung từ quan sát cục bộ. Heuristic thì có sẵn quy ước đó.
4. **Không phải thuật toán vô vọng.**
   - Chỉ cần đối thủ khó hơn Random (late_mixed60, gặp aggr@0.5 và aggr@0.2), RL đã từ 0% lên 15–35% trước 3 heuristic mạnh nhất, và lên 62–68% trước hedgehog và zoneeco. Không run nào gặp 5 heuristic này lúc train.
   - Bước tiếp theo tự nhiên là train với `make_strong_league()`. Bắt đầu ở noise 0.3 rồi giảm dần, chọn đối thủ theo PFSP p(1−p), và mở các mức khó hơn khi đã đủ năng lực. Giữ hedgehog và zoneeco để kiểm tra tổng quát hoá.

**Giới hạn:**
- 20 ván mỗi cặp, nên sai số khoảng ±0.1 cho tỉ lệ thắng ở giữa khoảng.
- Các ô 0.00 thì chắc chắn: 0/20 ván, và đúng như vậy ở mọi seed.
