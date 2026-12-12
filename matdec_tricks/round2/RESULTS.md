# Kết quả thí nghiệm trick cho MAT-Dec — vòng 2

_Tự sinh bởi `aggregate.py` lúc 2026-12-04 22:52 (giờ container, UTC). Cách đọc và mô tả từng trick: xem README.md._

Mỗi trick bật **một mình** trên baseline vòng này (= combo vòng trước), 20 phút CPU mỗi run (3 run song song), đánh giá 16 ván/đối thủ trên seed riêng. **Thang** = trung bình điểm S_B gặp Random, aggr@0.5, aggr@0.2, aggr@0.1. **Δ** = thang của trick − thang baseline; **SE** là sai số chuẩn của Δ — |Δ| < 2·SE thì chưa kết luận được. Cột **base** chỉ để báo cáo, không dùng để chọn.

| trick | mô tả | n | thang | Δ (SE) | aggr@0.1 | base | thắng base | env steps | vòng | s/vòng (thu thập / cập nhật) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | combo vòng 1 (team_mix 0.5, time_coef 0.005, critic_every 4) | 4 | 0.838 ± 0.07 | – | 0.505 ± 0.24 | 0.914 ± 0.02 | 0.98 ± 0.0 | 24064 | 47 | 25 (5 / 18) |
| small_critic | critic nhỏ: d_model 32, 1 lớp attention | 4 | 0.881 ± 0.04 | +0.044 (0.047) | 0.642 ± 0.16 | 0.909 ± 0.03 | 0.98 ± 0.0 | 24192 | 47 | 25 (5 / 18) |
| valuenorm_slow | ValueNorm với beta 0.999 | 4 | 0.831 ± 0.03 | -0.007 (0.043) | 0.463 ± 0.09 | 0.910 ± 0.03 | 0.98 ± 0.0 | 23552 | 46 | 26 (5 / 18) |
| lam_0.9 | GAE lambda 0.9 | 4 | 0.804 ± 0.07 | -0.033 (0.057) | 0.417 ± 0.21 | 0.924 ± 0.01 | 1.00 ± 0.0 | 26880 | 52 | 23 (4 / 16) |
| critic_every8 | critic chỉ học 1/8 minibatch | 4 | 0.793 ± 0.02 | -0.044 (0.042) | 0.321 ± 0.10 | 0.783 ± 0.21 | 0.81 ± 0.3 | 26624 | 52 | 23 (5 / 15) |
| time_x2 | phạt thời gian 0.01/bước | 4 | 0.793 ± 0.02 | -0.044 (0.042) | 0.333 ± 0.07 | 0.898 ± 0.05 | 0.97 ± 0.1 | 24192 | 47 | 25 (5 / 18) |
| epochs2 | 2 epoch PPO thay vì 4 | 4 | 0.779 ± 0.06 | -0.059 (0.052) | 0.328 ± 0.15 | 0.922 ± 0.01 | 0.98 ± 0.0 | 37632 | 74 | 16 (5 / 9) |
| mixed_opp | đối thủ cố định: Random + aggr@0.5 + aggr@0.2 | 4 | 0.696 ± 0.07 | -0.141 (0.056) | 0.151 ± 0.06 | 0.734 ± 0.15 | 0.77 ± 0.2 | 28160 | 55 | 22 (6 / 14) |
| curriculum_fast | curriculum nhanh: ngưỡng 0.6, cửa sổ 8, bước 0.2 | 4 | 0.629 ± 0.14 | -0.208 (0.091) | 0.215 ± 0.25 | 0.647 ± 0.04 | 0.56 ± 0.1 | 32128 | 63 | 19 (5 / 12) |
| anchored_self_play | mixed_opp + bản sao của mình từ phút 10 | 4 | 0.591 ± 0.07 | -0.247 (0.059) | 0.070 ± 0.01 | 0.118 ± 0.04 | 0.05 ± 0.1 | 28672 | 56 | 21 (6 / 13) |
| team_mix1 | reward = 100% trung bình đội | 4 | 0.317 ± 0.08 | -0.520 (0.061) | 0.020 ± 0.01 | 0.028 ± 0.01 | 0.00 ± 0.0 | 24832 | 48 | 24 (5 / 17) |
| combo | ghép các trick tốt ở giai đoạn 1 của vòng 2 | 6 | 0.859 ± 0.07 | +0.022 (0.051) | 0.573 ± 0.24 | 0.839 ± 0.11 | 0.90 ± 0.1 | 25344 | 50 | 24 (5 / 17) |

## Chẩn đoán hội tụ (3 vòng cuối)

Entropy ban đầu ≈ 2.4 (gần đều trên ~11 hành động hợp lệ). EV = explained variance của critic (1 = hoàn hảo). KL và clipfrac là trung bình mỗi vòng PPO; KL rất nhỏ (< 0.01) nghĩa là bước cập nhật còn dè dặt.

| trick | entropy cuối | EV cuối | KL TB | clipfrac TB | thang từng seed | base từng seed | ghi chú |
|---|---|---|---|---|---|---|---|
| baseline | 1.85 ± 0.0 | 0.77 ± 0.1 | 0.0069 ± 0.000 | 0.08 ± 0.0 | [0.818, 0.882, 0.733, 0.917] | [0.928, 0.875, 0.926, 0.928] |  |
| small_critic | 1.79 ± 0.2 | 0.60 ± 0.3 | 0.0068 ± 0.000 | 0.08 ± 0.0 | [0.88, 0.899, 0.819, 0.928] | [0.859, 0.923, 0.925, 0.931] |  |
| valuenorm_slow | 1.79 ± 0.2 | 0.56 ± 0.2 | 0.0067 ± 0.000 | 0.08 ± 0.0 | [0.807, 0.805, 0.867, 0.846] | [0.939, 0.923, 0.918, 0.858] |  |
| lam_0.9 | 1.76 ± 0.2 | 0.90 ± 0.0 | 0.0074 ± 0.001 | 0.09 ± 0.0 | [0.845, 0.741, 0.732, 0.9] | [0.91, 0.927, 0.934, 0.926] |  |
| critic_every8 | 1.83 ± 0.1 | 0.83 ± 0.0 | 0.0070 ± 0.000 | 0.08 ± 0.0 | [0.779, 0.768, 0.799, 0.826] | [0.939, 0.839, 0.931, 0.426] |  |
| time_x2 | 1.83 ± 0.0 | 0.77 ± 0.1 | 0.0066 ± 0.000 | 0.08 ± 0.0 | [0.761, 0.807, 0.798, 0.806] | [0.924, 0.813, 0.918, 0.936] |  |
| epochs2 | 1.77 ± 0.1 | 0.82 ± 0.0 | 0.0056 ± 0.000 | 0.06 ± 0.0 | [0.832, 0.741, 0.834, 0.708] | [0.898, 0.927, 0.929, 0.933] |  |
| mixed_opp | 1.88 ± 0.0 | 0.73 ± 0.0 | 0.0065 ± 0.000 | 0.08 ± 0.0 | [0.621, 0.76, 0.636, 0.767] | [0.659, 0.819, 0.93, 0.527] |  |
| curriculum_fast | 1.44 ± 0.2 | 0.43 ± 0.2 | 0.0074 ± 0.000 | 0.09 ± 0.0 | [0.606, 0.524, 0.522, 0.865] | [0.657, 0.626, 0.602, 0.702] | noise cuối 0.0; noise cuối 0.2; noise cuối 0.4; noise cuối 0.2 |
| anchored_self_play | 2.02 ± 0.1 | 0.66 ± 0.1 | 0.0067 ± 0.000 | 0.08 ± 0.0 | [0.519, 0.625, 0.525, 0.695] | [0.172, 0.123, 0.092, 0.082] |  |
| team_mix1 | 2.34 ± 0.0 | 0.07 ± 0.1 | 0.0024 ± 0.000 | 0.01 ± 0.0 | [0.26, 0.28, 0.454, 0.276] | [0.01, 0.033, 0.047, 0.023] |  |
| combo | 1.74 ± 0.2 | 0.66 ± 0.2 | 0.0067 ± 0.000 | 0.08 ± 0.0 | [0.936, 0.924, 0.82, 0.878, 0.727, 0.871] | [0.862, 0.925, 0.876, 0.925, 0.603, 0.845] |  |

## Ghép trick (giai đoạn 2)

Đã chọn: **small_critic** — quy tắc: ladder delta >= 0.02 (or the best two positive), one per exclusive group.
Cấu hình ghép: `{"team_mix": 0.5, "time_coef": 0.005, "critic_every": 4, "d_model": 32, "n_layers": 1}`.

Lưu ý: combo được chọn dựa trên chính các seed đánh giá này, nên điểm của nó hơi lạc quan (winner's curse). Muốn chắc thì đánh giá lại trên seed khác.
