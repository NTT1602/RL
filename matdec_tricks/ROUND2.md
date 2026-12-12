# Vòng 2: trick trên nền combo vòng 1

**Baseline mới** là `combo` của vòng 1: `team_mix` 0.5, `time_coef` 0.005, `critic_every` 4. Lý do chọn nằm ở [ANALYSIS.md](ANALYSIS.md):
- thang tương đương các cấu hình tốt nhất vòng 1;
- gặp base đạt 0.925 ± 0.02, cả 6 seed;
- chạy nhanh gấp đôi bản cơ bản.

Mọi cấu hình vòng 2 = baseline mới + **một** thay đổi. Chúng nằm trong `TRICKS2` của [matdec_tricks.py](matdec_tricks.py) và được chọn bằng biến môi trường `ROUND=2`.

**Quy trình giống vòng 1:**
1. Mỗi cấu hình chạy 4 seed × 20 phút CPU, 3 run song song.
2. Đánh giá trên seed riêng; base chỉ để báo cáo.
3. Tự ghép các trick làm thang tăng ≥ 0.02 (mỗi nhóm loại trừ chỉ lấy một), rồi chạy thêm 6 seed.

Phân tích: [ANALYSIS2.md](ANALYSIS2.md). Kết quả tự sinh ở [round2/RESULTS.md](round2/RESULTS.md), mỗi run có thư mục riêng `round2/runs/<cấu hình>_s<seed>/`.

## Các cấu hình và câu hỏi mỗi cái trả lời

| cấu hình | thay đổi | câu hỏi |
|---|---|---|
| `critic_every8` | critic học 1/8 số minibatch thay vì 1/4 | Tăng tốc còn có lợi không, hay critic bắt đầu học quá ít? |
| `small_critic` | critic d_model 32, 1 lớp attention (thay vì 64, 2 lớp) | Cách tăng tốc khác: critic nhỏ hơn nhưng học đủ mọi minibatch |
| `epochs2` | 2 epoch PPO | Vòng 1: 8 epoch làm hại vì giảm số vòng. Liệu 2 epoch (nhiều vòng hơn, mỗi vòng ít cập nhật hơn) có tốt hơn 4? |
| `valuenorm_slow` | ValueNorm với β = 0.999 | Vòng 1, ValueNorm với β = 0.99 làm EV sụt (0.17). Lỗi do β quá nhỏ hay do bản thân ý tưởng? |
| `team_mix1` | reward = 100% trung bình đội | 50% đội đã tăng EV từ 0.51 lên 0.83. Thuần đội thì sao? Có thể mất tín hiệu cá nhân, nhất là chuyện quân nào tiến lên. |
| `time_x2` | phạt thời gian 0.01/bước | Phạt mạnh hơn có giúp chốt ván nhanh hơn, hay làm policy liều? |
| `mixed_opp` | đối thủ cố định: Random + aggr@0.5 + aggr@0.2, đều nhau | Sau khoảng 10 phút, Random đã bị thắng 100% nên không dạy thêm được gì. Đối thủ có độ khó vừa phải có giúp không? |
| `anchored_self_play` | `mixed_opp` + từ phút 10 thêm bản sao của chính mình (3 phút một bản, tối đa 6) | Vòng 1, self-play thuần làm sập policy (−0.28). Neo bằng heuristic và bắt đầu muộn có cứu được không? |
| `curriculum_fast` | curriculum: ngưỡng lên 0.6, cửa sổ 8 ván, bước 0.2 | Vòng 1, curriculum kẹt ở mức nhiễu 0.9. Tham số nhanh hơn có làm curriculum tiến xa không? |
| `lam_0.9` | GAE λ = 0.9 (thay vì 0.95) | Advantage ít nhiễu hơn, đổi lại bias nhiều hơn. Có hợp khi EV của critic còn thấp không? |

**Ba nhóm loại trừ khi ghép:**
- đối thủ: `mixed_opp` / `anchored_self_play` / `curriculum_fast`;
- tăng tốc: `critic_every8` / `small_critic` / `epochs2`;
- reward: `team_mix1` và `time_x2` mỗi cái tự đứng một nhóm.

**Lưu ý khi đọc kết quả:** `mixed_opp` và `anchored_self_play` train với aggr@0.5 và aggr@0.2, mà hai đối thủ này cũng nằm trong thang đánh giá (trên seed khác). Vì vậy điểm thang của chúng có lợi thế "đã gặp đối thủ". Cột **aggr@0.1** và **base**, hai đối thủ không gặp lúc train, mới là thước đo khái quát hóa công bằng cho hai cấu hình này.

## Chạy lại

```bash
ROUND=2 MINUTES=20 CONC=3 SEEDS=1,2,3,4 python run_all.py round2/runs        # resumable
ROUND=2 python aggregate.py round2/runs                                       # -> round2/RESULTS.md
ROUND=2 python matdec_tricks.py mixed_opp 1 20 round2/runs                    # một cấu hình, một seed
```
