# Phân tích kết quả trick MAT-Dec (đêm 03→04/12/2026)

Số liệu đầy đủ ở [RESULTS.md](RESULTS.md), mô tả trick ở [README.md](README.md).

**Điều kiện chạy:** mỗi trick bật một mình, 4 seed × 20 phút CPU. **Thang** là trung bình điểm S_B gặp Random, aggr@0.5, aggr@0.2 và aggr@0.1. **Base** chỉ để báo cáo, không dùng để chọn.

## 1. Kết quả tóm tắt

| nhóm | trick | Δ thang (SE) | ghi chú |
|---|---|---|---|
| có vẻ giúp, chưa chắc | `team_reward` | +0.033 (0.046) | EV của critic tăng từ 0.51 lên **0.83**: đây là thay đổi rõ nhất trong cả đợt |
| | `time_penalty` | +0.029 (0.023) | 4 seed ổn định nhất (sd 0.01), khoảng 1,3 SE |
| | `critic_sub` | +0.028 (0.038) | 51 vòng PPO so với 30, gần gấp đôi số bước môi trường |
| | `entropy_decay` | +0.016 (0.045) | không rõ |
| trung tính, nhưng **làm một seed sập khi gặp base** | `state_token`, `valuenorm`, `lr_x3` | −0.01 → −0.025 | mỗi trick có một seed chỉ được 0.13–0.34 khi gặp base |
| **có hại rõ** (≥ 2 SE) | `self_play` | **−0.283** (0.024) | aggr@0.1 chỉ còn 0.064 |
| | `all_agents` | **−0.177** (0.062) | 16 vòng so với 30 |
| | `epochs8` | **−0.175** (0.081) | 16 vòng so với 30 |
| có hại, chưa chắc | `curriculum` | −0.087 (0.066) | nhiễu chỉ giảm từ 1.0 xuống 0.9 |
| **giai đoạn 2** | `combo` = team_reward + time_penalty + critic_sub | +0.009 (0.033) | thang không tăng thêm, nhưng gặp base **0.925 ± 0.02, thắng 99%**, cả 6 seed đều ≥ 0.88 |

## 2. Insight

**1. Với ngân sách 20 phút CPU, số vòng cập nhật PPO là yếu tố quyết định.**
- Trick nào làm giảm số vòng thì thua rõ: `epochs8` và `all_agents` chỉ còn 16 vòng.
- Trick tăng số vòng thì có lợi: `critic_sub` được 51 vòng, `combo` được 61 vòng.
- Ở bản cơ bản, khoảng 80% thời gian mỗi vòng là bước cập nhật, chủ yếu do critic transformer xử lý cả 81 token.
- `all_agents` cho thấy giả định "81 quân dùng chung policy nên mẫu rất giống nhau" là đúng: học trên 25% quân là đủ, thêm mẫu chỉ làm chậm.

**2. Tăng cỡ bước không làm KL tăng như kỳ vọng.**
- `epochs8` (KL 0.0094) và `lr_x3` (0.0096) chỉ nhích nhẹ so với 0.0078, và đều làm kết quả kém ổn định hơn: `lr_x3` có một seed gặp base chỉ được 0.34.
- Vậy "KL nhỏ thì cứ tăng bước" không đúng ở đây. Nhiều khả năng nhiễu của advantage mới là giới hạn: EV của critic chỉ khoảng 0.5.

**3. Chất lượng critic quan trọng hơn kích thước bước.**
- `team_reward` làm EV tăng từ 0.51 lên 0.83. Trung bình reward của cả đội ít nhiễu hơn reward riêng từng quân, nên critic dễ dự đoán hơn.
- Đây là trick gắn với MAT-Dec nhất: critic attention nhìn cả đội nên rất hợp để dự đoán giá trị cấp đội.
- `combo` giữ được EV 0.78.

**4. `time_penalty` sửa đúng lỗi "kéo ván đến 500 bước".**
- Baseline seed 1 hòa với base (0.604, ván dài 500 bước). Có `time_penalty`, seed đó đạt 0.942 và kết thúc ván ở khoảng 44 bước.
- Trong `rl_ablation`, đổi cả reward sang kiểu S_B làm tụt điểm; còn ở đây chỉ thêm một thành phần nhỏ thì không hại gì. **Đổi reward từng thành phần một an toàn hơn đổi cả cụm.**

**5. Self-play thuần làm hỏng policy.**
- Các bản sao đầu tiên còn yếu, gần như ngẫu nhiên. Learner học cách thắng chính mình ở mức đó, nên vẫn thắng aggr@0.5 (0.948) nhưng sập trước heuristic thật (aggr@0.2 chỉ 0.133).
- EV âm (−0.13) vì đối thủ đổi liên tục, critic không theo kịp.
- Muốn self-play có ích thì cần đối thủ neo cố định như heuristic, hoặc chỉ bắt đầu khi policy đã đủ mạnh.

**6. Curriculum đúng ý tưởng nhưng sai tham số cho ngân sách này.**
- Phải đến khoảng 9.7k bước môi trường (hơn nửa ngân sách), nhiễu mới giảm được lần đầu từ 1.0 xuống 0.9.
- Lý do: cần trung bình 24 ván > 0.75, mà ván gặp đối thủ gần ngẫu nhiên lại dài. Vì vậy learner chủ yếu đấu với một đối thủ ngẫu nhiên có mask.
- Cần nghiên cứu thêm trước khi kết luận curriculum vô dụng (xem mục 3).

**7. `valuenorm` có thể do cài đặt chứ chưa chắc là ý tưởng tồi.**
- EV chỉ 0.17 ± 0.4. Với β = 0.99 và chỉ khoảng 30 lần cập nhật, mean/std thay đổi mạnh mỗi vòng, nên mục tiêu của critic liên tục dịch chuyển.
- MAPPO gốc dùng β = 0.99999 và cập nhật theo minibatch. Nên thử lại với β lớn hơn trước khi bỏ.

**8. Độ lệch giữa các seed rất lớn.**
- Riêng baseline, điểm gặp base dao động 0.60–0.93.
- Với 4 seed, chỉ những hiệu ứng khoảng ≥ 0.05 mới phân biệt được.
- Ba trick dương đều dưới 2 SE, nên **chưa thể nói chắc trick nào trong số đó có tác dụng**. Điều chắc chắn là những trick có hại.

## 3. Gợi ý bước tiếp theo

1. **Lấy `combo` làm baseline mới** (`{"team_mix": 0.5, "time_coef": 0.005, "critic_every": 4}`). Thang tương đương, nhưng ổn định hơn hẳn khi gặp base (cả 6 seed ≥ 0.88) và chạy nhanh gấp đôi.
2. **Tiếp tục tối ưu tốc độ**, vì đây vẫn là đòn bẩy lớn nhất:
   - thử `critic_every` = 8;
   - giảm `d_model`/`n_layers`;
   - critic chỉ học trên một phần env-step;
   - chạy GPU cho bài nộp 60 phút.
3. **Đối thủ là câu hỏi mở chính.** Sau khoảng 10 phút, Random đã bị thắng gần như 100%. Nên thử:
   - curriculum với `cur_up` ≈ 0.6, `cur_window` ≈ 8 và `cur_step` ≈ 0.2;
   - hoặc trộn cố định Random + aggr@0.5 + aggr@0.2;
   - hoặc self-play có neo heuristic, chỉ bật sau khoảng 10 phút.
4. **Thử lại `valuenorm` với β = 0.999 hoặc 0.9999** trên nền `combo`.
5. **Khi chốt phương án, chạy ≥ 6 seed** và đánh giá trên một bộ seed khác: `SEED0` trong `eval_ladders.py`, hoặc dùng EVAL_SEED của kit chỉ để báo cáo.

Chạy thử một cấu hình: `python matdec_tricks.py ten_moi 1 20 runs '{"team_mix": 0.5, "time_coef": 0.005, "critic_every": 8}'`.
