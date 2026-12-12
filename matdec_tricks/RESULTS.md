# Kết quả thí nghiệm trick cho MAT-Dec

_Tự sinh bởi `aggregate.py` lúc 2026-12-04 00:16 (giờ container, UTC). Cách đọc và mô tả từng trick: xem README.md._

Mỗi trick bật **một mình** trên MAT-Dec cơ bản, 20 phút CPU mỗi run (3 run song song), đánh giá 16 ván/đối thủ trên seed riêng. **Thang** = trung bình điểm S_B gặp Random, aggr@0.5, aggr@0.2, aggr@0.1. **Δ** = thang của trick − thang baseline; **SE** là sai số chuẩn của Δ — |Δ| < 2·SE thì chưa kết luận được. Cột **base** chỉ để báo cáo, không dùng để chọn.

| trick | mô tả | n | thang | Δ (SE) | aggr@0.1 | base | thắng base | env steps | vòng | s/vòng (thu thập / cập nhật) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | MAT-Dec cơ bản (không trick) | 4 | 0.822 ± 0.04 | – | 0.431 ± 0.13 | 0.816 ± 0.13 | 0.88 ± 0.2 | 15104 | 30 | 42 (5 / 35) |
| team_reward | reward = 50% cá nhân + 50% trung bình đội | 4 | 0.854 ± 0.07 | +0.033 (0.046) | 0.539 ± 0.27 | 0.863 ± 0.07 | 0.92 ± 0.1 | 16896 | 33 | 36 (4 / 30) |
| time_penalty | phạt thời gian 0.005/bước | 4 | 0.850 ± 0.01 | +0.029 (0.023) | 0.520 ± 0.05 | 0.885 ± 0.07 | 0.95 ± 0.1 | 16768 | 33 | 36 (4 / 30) |
| critic_sub | critic chỉ học 1/4 minibatch | 4 | 0.849 ± 0.05 | +0.028 (0.038) | 0.540 ± 0.18 | 0.885 ± 0.05 | 0.94 ± 0.1 | 26240 | 51 | 25 (5 / 18) |
| entropy_decay | hệ số entropy giảm tuyến tính 0.01 → 0 | 4 | 0.838 ± 0.07 | +0.016 (0.045) | 0.507 ± 0.23 | 0.866 ± 0.07 | 0.91 ± 0.1 | 17664 | 34 | 34 (4 / 28) |
| state_token | thêm token trạng thái toàn cục cho critic | 4 | 0.812 ± 0.09 | -0.010 (0.056) | 0.473 ± 0.27 | 0.737 ± 0.35 | 0.77 ± 0.4 | 14720 | 29 | 44 (5 / 36) |
| valuenorm | chuẩn hoá giá trị (ValueNorm của MAPPO) | 4 | 0.797 ± 0.08 | -0.024 (0.053) | 0.409 ± 0.21 | 0.631 ± 0.33 | 0.62 ± 0.4 | 15488 | 30 | 41 (5 / 34) |
| lr_x3 | learning rate x3 | 4 | 0.797 ± 0.10 | -0.025 (0.063) | 0.439 ± 0.18 | 0.696 ± 0.23 | 0.72 ± 0.3 | 15360 | 30 | 41 (5 / 34) |
| curriculum | đối thủ: heuristic, nhiễu giảm dần khi thắng | 4 | 0.735 ± 0.11 | -0.087 (0.066) | 0.328 ± 0.18 | 0.633 ± 0.33 | 0.66 ± 0.4 | 17664 | 34 | 34 (4 / 28) |
| epochs8 | 8 epoch PPO thay vì 4 | 4 | 0.647 ± 0.13 | -0.175 (0.081) | 0.164 ± 0.14 | 0.496 ± 0.43 | 0.50 ± 0.5 | 8192 | 16 | 75 (5 / 68) |
| all_agents | actor học trên 100% quân (thay vì 25%) | 4 | 0.645 ± 0.10 | -0.177 (0.062) | 0.112 ± 0.05 | 0.255 ± 0.15 | 0.20 ± 0.2 | 8064 | 16 | 74 (4 / 68) |
| self_play | đối thủ: Random + bản sao của chính mình | 4 | 0.539 ± 0.02 | -0.283 (0.024) | 0.064 ± 0.01 | 0.257 ± 0.32 | 0.22 ± 0.4 | 17408 | 34 | 34 (6 / 26) |
| combo | ghép các trick tốt ở giai đoạn 1 | 6 | 0.831 ± 0.06 | +0.009 (0.033) | 0.471 ± 0.19 | 0.925 ± 0.02 | 0.99 ± 0.0 | 31061 | 61 | 20 (4 / 14) |

## Chẩn đoán hội tụ (3 vòng cuối)

Entropy ban đầu ≈ 2.4 (gần đều trên ~11 hành động hợp lệ). EV = explained variance của critic (1 = hoàn hảo). KL và clipfrac là trung bình mỗi vòng PPO; KL rất nhỏ (< 0.01) nghĩa là bước cập nhật còn dè dặt.

| trick | entropy cuối | EV cuối | KL TB | clipfrac TB | thang từng seed | base từng seed | ghi chú |
|---|---|---|---|---|---|---|---|
| baseline | 1.81 ± 0.1 | 0.51 ± 0.1 | 0.0078 ± 0.001 | 0.10 ± 0.0 | [0.799, 0.886, 0.809, 0.793] | [0.604, 0.927, 0.926, 0.809] |  |
| team_reward | 1.83 ± 0.0 | 0.83 ± 0.0 | 0.0074 ± 0.001 | 0.09 ± 0.0 | [0.942, 0.761, 0.897, 0.817] | [0.765, 0.932, 0.817, 0.937] |  |
| time_penalty | 1.85 ± 0.0 | 0.55 ± 0.1 | 0.0079 ± 0.000 | 0.10 ± 0.0 | [0.844, 0.845, 0.875, 0.838] | [0.942, 0.917, 0.92, 0.76] |  |
| critic_sub | 1.80 ± 0.0 | 0.55 ± 0.1 | 0.0078 ± 0.000 | 0.09 ± 0.0 | [0.898, 0.905, 0.788, 0.806] | [0.918, 0.877, 0.938, 0.809] |  |
| entropy_decay | 1.76 ± 0.1 | 0.44 ± 0.2 | 0.0076 ± 0.000 | 0.09 ± 0.0 | [0.794, 0.757, 0.931, 0.87] | [0.837, 0.936, 0.93, 0.76] |  |
| state_token | 1.83 ± 0.0 | 0.56 ± 0.1 | 0.0085 ± 0.000 | 0.11 ± 0.0 | [0.674, 0.925, 0.829, 0.819] | [0.13, 0.933, 0.938, 0.948] |  |
| valuenorm | 1.87 ± 0.1 | 0.17 ± 0.4 | 0.0083 ± 0.000 | 0.11 ± 0.0 | [0.655, 0.871, 0.825, 0.839] | [0.137, 0.923, 0.937, 0.527] |  |
| lr_x3 | 1.88 ± 0.1 | 0.29 ± 0.5 | 0.0096 ± 0.001 | 0.12 ± 0.0 | [0.619, 0.846, 0.858, 0.865] | [0.341, 0.862, 0.923, 0.656] |  |
| curriculum | 1.93 ± 0.0 | 0.27 ± 0.4 | 0.0076 ± 0.001 | 0.09 ± 0.0 | [0.779, 0.566, 0.736, 0.859] | [0.763, 0.069, 0.938, 0.764] | noise cuối 0.9; noise cuối 0.9; noise cuối 0.9; noise cuối 0.9 |
| epochs8 | 2.02 ± 0.2 | 0.31 ± 0.1 | 0.0094 ± 0.000 | 0.12 ± 0.0 | [0.487, 0.548, 0.819, 0.733] | [0.038, 0.098, 0.925, 0.924] |  |
| all_agents | 1.85 ± 0.3 | 0.36 ± 0.0 | 0.0092 ± 0.000 | 0.11 ± 0.0 | [0.492, 0.739, 0.616, 0.733] | [0.045, 0.211, 0.448, 0.314] |  |
| self_play | 1.96 ± 0.1 | -0.13 ± 0.8 | 0.0074 ± 0.000 | 0.09 ± 0.0 | [0.535, 0.517, 0.538, 0.566] | [0.055, 0.062, 0.81, 0.1] |  |
| combo | 1.77 ± 0.1 | 0.78 ± 0.1 | 0.0068 ± 0.000 | 0.08 ± 0.0 | [0.74, 0.837, 0.818, 0.925, 0.859, 0.808] | [0.923, 0.935, 0.877, 0.938, 0.942, 0.935] |  |

## Ghép trick (giai đoạn 2)

Đã chọn: **team_reward, time_penalty, critic_sub** — quy tắc: ladder delta >= 0.02 (or the best two positive), one per exclusive group.
Cấu hình ghép: `{"team_mix": 0.5, "time_coef": 0.005, "critic_every": 4}`.

Lưu ý: combo được chọn dựa trên chính các seed đánh giá này, nên điểm của nó hơi lạc quan (winner's curse). Muốn chắc thì đánh giá lại trên seed khác.
