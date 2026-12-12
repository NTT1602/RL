# Phân tích vòng 2

Số liệu đầy đủ ở [round2/RESULTS.md](round2/RESULTS.md), thiết kế ở [ROUND2.md](ROUND2.md). Vòng 2 chạy xong lúc 05:52 ngày 05/12. Đủ 50 run (44 run giai đoạn 1 + 6 run combo) đều train và đánh giá xong.

**Baseline** của vòng này là combo vòng 1 (`team_mix` 0.5, `time_coef` 0.005, `critic_every` 4). Kết quả lặp lại khớp vòng 1:

| | Thang | Gặp base |
|---|---|---|
| Vòng 1 (6 seed) | 0.831 | 0.925 |
| Vòng 2 (4 seed) | 0.838 | 0.914 |

## Tóm tắt

1. **Không trick nào thắng baseline một cách chắc chắn.** Trick tốt nhất là `small_critic`. Gộp 4 seed của nó với 6 seed combo, vì combo chính là `small_critic`, cho thang 0.868 ± 0.064 (10 run), so với baseline 0.838 ± 0.081 (4 run). Δ = +0.03, SE ≈ 0.045, nên chưa kết luận được. Gặp base, nó lại thấp hơn (0.867 so với 0.914), vì một seed chỉ đạt 0.60. **Đề xuất giữ baseline** (combo vòng 1). `small_critic` không tệ hơn, nhưng cũng chưa chứng minh được là tốt hơn.
2. **Đổi đối thủ là điều có hại nhất.** Cả ba cách cho đối thủ khó hơn (`mixed_opp`, `curriculum_fast`, `anchored_self_play`) đều làm thang giảm 0.14–0.25, với độ lệch hơn 2 SE. Hại nặng nhất là ở hai đối thủ chưa gặp lúc train là aggr@0.1 và base. Chi tiết ở mục 3.
3. **Reward thuần đội làm sập học** (`team_mix1`: −0.52, khoảng 8 SE). Mức trộn 50/50 của vòng 1 là đúng hướng.
4. **Nút cổ chai tốc độ giờ nằm ở actor, không còn ở critic**, nên các trick tăng tốc critic hết tác dụng.

## 1. Tốc độ: critic không còn là nút cổ chai

Thời gian trung bình mỗi vòng (seed 1, đơn vị giây):

| cấu hình | thu thập | tính V | cập nhật | tổng/vòng | số vòng trong 20 phút |
|---|---|---|---|---|---|
| baseline | 5.2 | 2.6 | 18.7 | 25 | 47 |
| small_critic | 5.2 | 2.3 | 18.2 | 25 | 47 |
| critic_every8 | 5.4 | 2.6 | 17.0 | 23 | 52 |
| epochs2 | 4.9 | 2.5 | 9.3 | 16 | 74 |

- Ở vòng 1, `critic_every 4` giảm thời gian cập nhật gần một nửa.
- Ở vòng này, critic nhỏ hơn chỉ tiết kiệm 0.5 s, còn học critic thưa hơn nữa (1/8) tiết kiệm 1.7 s.
- Hơn 15 s/vòng còn lại là thời gian **actor** chạy 4 epoch. Muốn nhanh hơn thì phải tối ưu actor (minibatch lớn hơn, số mẫu actor, GPU), không phải critic.

**Sửa lại một kết luận của vòng 1:** vòng 1 nói "bị giới hạn bởi tính toán: số vòng PPO quyết định". `epochs2` chạy được 74 vòng thay vì 47 nhưng thang vẫn giảm 0.059. Như vậy chỉ thêm vòng là chưa đủ; mỗi vòng còn phải học đủ từ dữ liệu của nó. 8 epoch (vòng 1) và 2 epoch (vòng này) đều kém hơn 4 epoch, nên 4 là điểm cân bằng ở ngân sách 20 phút.

## 2. Critic: EV cao không đồng nghĩa policy tốt

| cấu hình | Δ thang | EV cuối | ghi chú |
|---|---|---|---|
| lam_0.9 | −0.033 | **0.90** (cao nhất) | thang vẫn thấp hơn |
| critic_every8 | −0.044 | 0.83 | một seed gặp base chỉ 0.43 |
| valuenorm_slow | −0.007 | 0.56 | không còn seed nào sập |
| small_critic | +0.044 | 0.60 | |

- **`lam_0.9`** có EV cao nhất nhưng thang thấp hơn. λ nhỏ làm mục tiêu của V ngắn hạn hơn nên dễ khớp hơn, nhưng advantage bị bias nhiều hơn. EV chỉ là chẩn đoán, không nên dùng làm mục tiêu tối ưu.
- **`critic_every8`**: critic học quá ít nên policy bắt đầu kém ổn định (một seed gặp base chỉ còn 0.43). Mức 1/4 là đủ, 1/8 là quá.
- **`valuenorm_slow`** (β 0.999) gần như trung tính. Ở vòng 1, ValueNorm với β 0.99 làm một seed sập; với β 0.999 thì không còn seed nào sập. Vậy lỗi vòng 1 do β, nhưng ValueNorm cũng không đem lại lợi ích gì ở đây. Có thể bỏ khỏi danh sách.

## 3. Đối thủ: train với đối thủ mạnh khiến policy học cách né đánh

Điểm S_B và tỉ lệ thắng trên seed đánh giá (trung bình 4 seed). Cột cuối là độ dài ván (trung vị) khi gặp base; 500 là hết giờ.

| cấu hình | random | aggr@0.5 | aggr@0.2 | aggr@0.1 | base | độ dài ván gặp base |
|---|---|---|---|---|---|---|
| baseline | 0.999 / 1.00 | 0.960 / 1.00 | 0.886 / 0.95 | 0.505 / 0.47 | 0.914 / 0.98 | 61 |
| mixed_opp | 1.000 / 1.00 | 0.958 / 1.00 | 0.677 / 0.70 | 0.151 / 0.06 | 0.734 / 0.77 | 422 |
| curriculum_fast | 0.935 / 1.00 | 0.956 / 1.00 | 0.411 / 0.38 | 0.215 / 0.16 | 0.647 / 0.56 | 500 |
| anchored_self_play | 1.000 / 1.00 | 0.953 / 1.00 | 0.340 / 0.30 | 0.070 / 0.00 | 0.118 / 0.05 | 479 |

Ba điều đáng chú ý:

- **`mixed_opp` train trực tiếp với aggr@0.2, nhưng lại gặp aggr@0.2 kém hơn baseline (0.68 so với 0.89).** Lúc train, nó thắng aggr@0.2 khoảng 50% sau 20 phút, nhưng baseline chưa từng gặp aggr@0.2 mà vẫn đạt 0.89.
- **Ván kéo dài đến hết giờ.** Gặp base, baseline kết thúc ván sau khoảng 61 bước. Ba cấu hình này thường kéo đến 420–500 bước. Policy học được rằng khi đối thủ mạnh thì giữ khoảng cách đỡ bị phạt hơn là lao vào đánh. Phạt thời gian 0.005 chưa đủ để thắng được động lực đó.
- **Train với Random chỉ dạy một điều: "cả đội lao lên đánh"**, và điều đó lại tổng quát hoá tốt nhất. Đây cũng chính là chiến thuật của teacher heuristic mạnh nhất (xem heuristic_study).

Riêng từng cấu hình:

- **`curriculum_fast`** đã khắc phục lỗi vòng 1: mức nhiễu giảm được xuống 0.0–0.4, thay vì kẹt ở 0.9. Nhưng càng gặp đối thủ khó, policy càng thụ động. Khi nhiễu bằng 0, nó chỉ thắng 9% lúc train, và entropy giảm mạnh (1.44 so với 1.85).
- **`anchored_self_play`**: neo bằng heuristic không cứu được self-play. Gặp base chỉ còn 0.12, thấp nhất trong mọi cấu hình. Self-play làm policy chuyên đối phó chính nó, trong khi base là một kiểu đối thủ hoàn toàn khác.

**Giả thuyết cần kiểm tra:** cái hại không nằm ở bản thân đối thủ khó, mà ở hai điều:
- gặp đối thủ khó quá sớm, khi policy chưa biết đánh;
- reward cho phép hoà/kéo dài ván mà không bị phạt nặng.

## 4. Reward

| cấu hình | Δ thang | nhận xét |
|---|---|---|
| team_mix1 (100% đội) | **−0.520** | gặp base 0.03; entropy cuối 2.34 (lúc đầu ≈ 2.4), KL 0.0024, EV 0.07 |
| time_x2 (phạt 0.01/bước) | −0.044 | aggr@0.1 giảm 0.505 → 0.333 |

- **`team_mix1`: policy gần như không học gì.** Với 81 quân, trung bình đội làm hành động của từng quân gần như không ảnh hưởng đến reward của nó, nên advantage gần như là nhiễu. Thêm nữa, reward thưởng tiến lại gần địch (approach shaping) cũng bị pha loãng 81 lần. Phần reward cá nhân là bắt buộc. Có thể thử thêm mức 0.25 hoặc 0.75 để tìm điểm tốt nhất, nhưng 1.0 thì không dùng được.
- **`time_x2`**: phạt thời gian mạnh hơn không giúp gì, còn làm kém hơn khi gặp aggr@0.1. Mức 0.005 là đủ.

## 5. Độ tin cậy

- Thang của baseline có độ lệch chuẩn khoảng 0.07–0.08 giữa các seed. Với 4 seed mỗi bên, SE của Δ khoảng 0.045, nên chỉ phát hiện được thay đổi cỡ ±0.09 trở lên.
- Các kết quả **âm** ở trên đều đủ lớn để tin: đối thủ (−0.14 đến −0.25) và team_mix1 (−0.52).
- Các kết quả **dương** (+0.03 đến +0.04) thì chưa phân biệt được với nhiễu.
- Muốn xác nhận một cải thiện +0.03 cần khoảng 16 seed mỗi bên, hoặc đánh giá ít nhiễu hơn.

## Gợi ý cho vòng sau (nếu bạn muốn tự làm tiếp)

Sắp theo mức độ mình nghĩ là đáng thử nhất:

1. **Phạt hoà / hết giờ + đối thủ khó vào muộn.** Train với Random đến khi thắng 100% (khoảng phút 10), sau đó mới trộn aggr@0.5/0.2, đồng thời phạt nặng khi ván kết thúc do hết giờ. Đây là phép kiểm tra trực tiếp giả thuyết ở mục 3. Có thể dùng lại `snapshot_start_min` làm mẫu cho tham số "bắt đầu trộn đối thủ".
2. **Tăng tốc actor**: thử minibatch actor lớn hơn, hoặc chạy trên GPU. Vì phần cập nhật actor chiếm khoảng 70% mỗi vòng, đây là chỗ duy nhất còn nhiều dư địa tăng tốc.
3. **Quét `team_mix`** 0.25 / 0.75. Mức 0.5 tốt hơn 0 (vòng 1), còn 1.0 thì sập; điểm tối ưu nằm đâu đó trong khoảng này.
4. **Chạy ít cấu hình hơn nhưng nhiều seed hơn** (8 seed trở lên), để có thể kết luận được các thay đổi nhỏ cỡ +0.03.

Những hướng có thể bỏ: ValueNorm, λ 0.9, critic_every 8, 2 hay 8 epoch, phạt thời gian 0.01, reward thuần đội, self-play.
