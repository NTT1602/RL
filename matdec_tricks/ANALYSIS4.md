# Phân tích vòng 4

Số liệu đầy đủ và đồ thị ở [round4/RESULTS.md](round4/RESULTS.md). Thiết kế, lý thuyết và dự đoán viết trước khi chạy ở [ROUND4.md](ROUND4.md).

- **Quy mô:** 12 run × 180 phút CPU. Baseline có 4 seed, mỗi cấu hình còn lại có 2 seed.
- **Thời gian:** vòng chạy xong sáng 07/12.
- **Đánh giá:** mỗi checkpoint ở các mốc 10–150 phút và checkpoint cuối được chấm 16 ván cho mỗi đối thủ, đúng giao thức của vòng 1–3.
- **Gián đoạn:**
  - Máy ngủ khoảng 2 giờ trong batch 1. Việc này không ảnh hưởng kết quả, vì đồng hồ train dùng `time.monotonic` và không tính lúc máy ngủ.
  - Batch 2 bị dừng ở khoảng phút 36 rồi chạy lại từ đầu.

**Lưu ý chung.** Mỗi cấu hình chỉ có 2 seed, nên mọi so sánh giữa các cấu hình chỉ là gợi ý, trừ khi khác biệt rất lớn và cả hai seed cùng hướng. Kết luận mạnh nhất của vòng này nằm ở *hình dạng đường học*. Hình dạng đó lặp lại trên cả 12 run.

## Tóm tắt

1. **Học có một bước nhảy (pha chuyển) ở khoảng 100 vòng PPO.**
   - Entropy rơi từ khoảng 1.8 xuống khoảng 0.5. Cùng lúc, aggr@0.1 tăng từ khoảng 0.5 lên khoảng 0.75 và thang từ 0.85 lên 0.91.
   - Với actor nhỏ, bước nhảy xảy ra ở vòng 100–111, tức phút 44–50. Với actor lớn là vòng 84–93, tức phút 78–96.
   - Nó gắn với **số vòng cập nhật**, không gắn với thời gian.
2. **Toàn bộ vòng 1–3 đã đo ở pha *trước* bước nhảy.**
   - Run 20 phút chỉ được 31–56 vòng PPO, và entropy cuối vẫn còn 1.64–1.80.
   - Vì vậy các kết luận trước đây chỉ nói về việc trick làm policy đi nhanh hay chậm tới bước nhảy, chứ chưa nói được chất lượng cuối cùng. Điều này cũng giải thích vì sao mọi trick làm giảm số vòng PPO đều hại.
3. **Sau bước nhảy, baseline đứng ở khoảng 0.91–0.92 nhưng không ổn định.**
   - Một trên bốn seed sụp ở checkpoint cuối: thang 0.612, aggr@0.1 còn 0.13.
   - Một seed khác hoà hết giờ khi gặp aggr@0.1.
   - Điểm gặp base thì phẳng ở 0.93–0.95 suốt từ phút 20.
4. **Đối thủ khó hơn có ích nếu đưa vào sau bước nhảy.**
   - `late_mixed60` là cấu hình tốt nhất và ổn định nhất: thang 0.960, aggr@0.1 0.928, độ lệch giữa seed ≤ 0.01.
   - Ở vòng 2–3, cả 4 cấu hình đối thủ khó đều được bật trước bước nhảy và đều thất bại.
   - Điểm gặp base không tăng (0.940 so với 0.945). Lý do là base đã bị thắng 100% ván, nên điểm chỉ còn phụ thuộc số quân chết.
   - Mục 8 đo thêm trên heuristic không nhiễu và 4 kiểu heuristic chưa từng gặp lúc train. late_mixed60 thắng 85–100% tất cả, nên phần lợi **có** tổng quát hoá ra ngoài họ aggressive.
5. **Self-play sau bước nhảy vẫn hỏng.** Entropy tăng trở lại khoảng 1.7–2.0. Một seed thành thụ động hoàn toàn, 100% số ván train cuối hết giờ.
6. **Actor lớn hiệu quả hơn tính theo số vòng PPO, nhưng chậm gấp đôi.** Ở phút 60 nó chỉ được 0.794, so với 0.909 của baseline. Đến phút 180 thì vượt lên. Với ngân sách 60 phút trên CPU, actor nhỏ thắng.
7. **Base và thang cũ đã hết khả năng phân biệt** (mục 8).
   - Chính heuristic cũng thắng base 100%.
   - Đối thủ khó thật là heuristic *không nhiễu* chơi bên xanh. Khi cầm đỏ, heuristic thắng nó 0%. Baseline RL ở phút 60 thắng 38%, còn late_mixed60 ở phút 180 thắng 93%.

## 1. Bước nhảy ở khoảng 100 vòng PPO

Baseline, trung bình 4 seed:

| | 10 ph | 20 ph | 40 ph | 60 ph | 90 ph | 120 ph | 150 ph |
|---|---|---|---|---|---|---|---|
| thang | 0.770 | 0.837 | 0.847 | **0.909** | 0.910 | 0.915 | 0.921 |
| aggr@0.1 | 0.450 | 0.475 | 0.508 | **0.746** | 0.755 | 0.773 | 0.795 |
| gặp base | 0.696 | 0.916 | 0.931 | 0.930 | 0.944 | 0.944 | 0.944 |
| entropy | – | 1.84 | – | 0.79 | – | 0.39 | – |

Thời điểm entropy (trung bình trượt 5 vòng) lần đầu xuống dưới 1.0:

| run | vòng PPO | phút |
|---|---|---|
| baseline s1 / s2 / s3 / s4 | 111 / 100 / 100 / 107 | 45 / 44 / 46 / 50 |
| lr_anneal s1 / s2 | 111 / 129 | 45 / 59 |
| big_actor s1 / s2 | 84 / 93 | 78 / 96 |

Các run `late_*` cùng seed với baseline đều có bước nhảy ở đúng vòng 111 (seed 1) và vòng 100 (seed 2). Điều này khớp với việc chúng train giống hệt baseline cho tới phút 60.

**Cách đọc.**
- Trước bước nhảy, policy còn gần ngẫu nhiên: entropy 1.8, trong khi chia đều trên khoảng 11 hành động hợp lệ là 2.4.
- Đến khoảng vòng 100, policy "chốt" vào một kiểu chơi gần như tất định. Kiểu chơi đó tổng quát hoá sang aggr@0.1 tốt hơn hẳn.
- Thời điểm này đo bằng số vòng cập nhật chứ không phải thời gian. Actor lớn chậm gấp đôi mỗi vòng (56 s so với 28 s), nên tới muộn gấp đôi tính theo phút, nhưng lại sớm hơn một chút tính theo vòng (84–93 so với 100–111).
- Vì sao entropy rơi đột ngột chứ không giảm đều thì mình chưa giải thích được bằng số liệu hiện có. Đây là một câu hỏi mở.

**Hệ quả cho vòng 1–3.**
- Baseline 20 phút ở vòng 3 chỉ có 31–56 vòng PPO, và entropy cuối 1.64–1.80. Tất cả đều ở pha trước bước nhảy.
- Vì vậy các trick ở vòng 1–3 thực chất được chấm theo **tốc độ tiến tới bước nhảy**, chứ không phải chất lượng cuối.
- Cách đọc này giải thích ba điều:
  - vì sao các trick làm giảm số vòng PPO (`all_agents`, `epochs8`) đều hại. Ngược lại, tăng số vòng bằng cách bớt dữ liệu mỗi vòng (`rollout_32`, `epochs2`) cũng hại, nên cái quyết định có lẽ là số vòng cập nhật *đủ dữ liệu*;
  - vì sao `ent_0.003` không làm entropy cuối thấp hơn;
  - vì sao Δ giữa các trick nhỏ hơn nhiễu.
- Các trick có ích *sau* bước nhảy chưa bao giờ được đo đúng.

## 2. Sau bước nhảy: đứng yên nhưng chưa vững

Checkpoint tốt nhất trong các mốc đã chấm so với checkpoint cuối:

| run | tốt nhất | cuối | ghi chú cho checkpoint cuối |
|---|---|---|---|
| baseline_s1 | 0.924 (60 ph) | **0.612** | aggr@0.2 0.37 (dài 232 bước), aggr@0.1 0.13; base vẫn 0.93 |
| baseline_s3 | 0.939 (90 ph) | 0.900 | aggr@0.1 0.71, ván dài trung vị 500 bước (hết giờ) |
| lr_anneal_s1 | 0.952 (60 ph) | 0.925 | |
| late_self60_s2 | 0.927 (60 ph) | **0.575** | hết giờ ở hầu hết các trận |
| 8 run còn lại | ≈ cuối | ≈ tốt nhất | gồm cả 2 run `late_mixed60` và 2 run `big_actor` |

**Giả thuyết.**
- Từ khoảng phút 20, term40 gặp Random đã bằng 1.000: learner thắng tuyệt đối đối thủ train, nên tín hiệu học chỉ còn đến từ shaping.
- Không có gì giữ hành vi của policy khi gặp các heuristic, vì chúng không có mặt lúc train. Policy có thể trôi theo những hướng vô hại với Random nhưng tai hại với aggr@0.x.
- Base không bị ảnh hưởng: baseline_s1 vẫn được 0.93 gặp base trong khi gặp aggr@0.1 chỉ còn 0.13.

**Hệ quả thực tế.** Nộp checkpoint cuối là đặt cược. Có hai cách rẻ để giảm rủi ro:
- chọn checkpoint bằng thang heuristic trên `validation_seeds()`, không dùng base và không dùng EVAL_SEED;
- hoặc lấy trung bình trọng số vài checkpoint cuối (SWA).

## 3. Đối thủ khó: thời điểm quyết định tất cả

| | 60 ph | 90 ph | 120 ph | 150 ph | cuối |
|---|---|---|---|---|---|
| baseline (4 seed), thang | 0.909 | 0.910 | 0.915 | 0.921 | 0.851 ± 0.16 |
| late_mixed60 (2 seed), thang | 0.941 | 0.955 | 0.956 | 0.959 | **0.960 ± 0.00** |
| baseline, aggr@0.1 | 0.746 | 0.755 | 0.773 | 0.795 | 0.654 ± 0.36 |
| late_mixed60, aggr@0.1 | 0.874 | 0.921 | 0.921 | 0.927 | **0.928 ± 0.01** |
| late_self60 (2 seed), thang | 0.909 | 0.746 | 0.654 | 0.675 | 0.765 ± 0.27 |
| late_self60, aggr@0.1 | 0.748 | 0.203 | 0.201 | 0.209 | 0.495 ± 0.61 |

So ghép cặp trên cùng seed 1 và 2 ở checkpoint cuối:
- baseline: 0.612 và 0.953;
- late_mixed60: 0.959 và 0.961.

**late_mixed60 thành công.**
- Đối thủ train là aggr@0.5 và aggr@0.2. Learner thắng chúng ở mức 0.97 và 0.94 (term40), nghĩa là tín hiệu học chưa bão hoà như khi chỉ gặp Random.
- Không có pha tụt sau khi đổi đối thủ: thang tăng ngay từ 0.941 lên 0.955.
- Hai seed gần như trùng nhau từ phút 90.
- So với vòng 2–3: `mixed`, `curriculum_fast`, `self_play_anchor` và `late_mixed` (đổi ở phút 10) đều bật đối thủ khó trước bước nhảy, và cả 4 đều hỏng theo cùng một cách: policy thành thụ động. Giả thuyết "lỗi nằm ở thời điểm" trong ROUND4.md được củng cố.

**Hạn chế lớn.**
- aggr@0.5 và aggr@0.2 nằm ngay trong thang. aggr@0.1 cũng cùng họ, chỉ ít nhiễu hơn.
- Đối thủ duy nhất thật sự nằm ngoài lúc train là base, và gặp base thì **không tăng** (0.940 so với 0.945).
- Khi gặp base, late_mixed60 chết 57–64% quân, còn baseline seed 2–4 chỉ chết 50–51%. Với 2 seed thì đây chưa phải khác biệt đáng tin.
- Muốn biết phần lợi có tổng quát hoá hay không, cần đối thủ không thuộc họ aggressive. Đó là vai trò của 5 heuristic mới đề xuất.
- **Cập nhật sau khi đo (mục 8):** hạn chế này không xảy ra.
  - late_mixed60 thắng 85–100% trước zone, greenhold, pincer và teacher (chọn mục tiêu máu cao nhất). Không run nào từng gặp 4 kiểu này lúc train.
  - Nó cũng thắng aggr@0.0 85–100%.
  - Base không tăng chỉ vì base quá yếu: ván nào cũng đã thắng.

**late_self60 hỏng.**
- Sau phút 60, entropy tăng lại từ 0.8 lên 1.7–2.0, tức policy quay về gần ngẫu nhiên.
- term40 gặp đối thủ train dao động 0.2–0.7. Điểm gặp từng bản sao trải từ 0.06 đến 0.92: bản sao mạnh yếu rất khác nhau và thay đổi liên tục.
- Seed 2 kết thúc bị động hoàn toàn: 100% số ván train cuối hết giờ, và ván dài trung vị 500 bước cả khi gặp aggr lẫn base.
- Seed 1 lại cho kết quả gặp base tốt nhất cả vòng: 0.968, chỉ chết 32%. Self-play có thể mang lại thứ khác hẳn, nhưng phương sai quá lớn.
- **Giả thuyết:**
  - Bản sao chơi bên xanh, mà engine nghiêng về bên xanh: hai heuristic giống nhau đấu nhau thì xanh thắng 97%. Vì vậy bản sao mạnh hơn chính learner.
  - Learner thua phần lớn số ván, tín hiệu nhiễu, và bonus entropy kéo policy về phía phân phối đều.
  - Muốn sửa cần chọn đối thủ kiểu PFSP p(1−p), tức tránh các bản sao thắng quá chắc, hoặc thêm nhiễu cho bản sao.

## 4. Actor lớn: tốt hơn tính theo vòng, thua tính theo phút

| | vòng PPO | phút 60 | phút 150 | cuối | aggr@0.1 cuối |
|---|---|---|---|---|---|
| baseline | 362–412 | 0.909 | 0.921 | 0.851 (bỏ s1: 0.931) | 0.654 |
| big_actor | 178–207 | 0.794 | 0.941 | 0.947 ± 0.01 | 0.893 |

- **So theo số vòng:** big_actor ở checkpoint cuối (178–207 vòng) được 0.947. Baseline ở phút 90 (173–212 vòng) được 0.910. Vậy mỗi vòng PPO của mạng lớn đáng giá hơn.
- **Ở phút 60 (ngân sách notebook):** big_actor mới qua bước nhảy được một nửa, kém baseline 0.115. Với CPU và 60 phút thì không nên dùng.
- **Trên GPU:** chi phí mỗi vòng sẽ không còn tăng tuyến tính theo kích thước mạng, nên đáng thử lại.

## 5. lr_anneal: một khoản bảo hiểm, không phải một cải thiện

- Checkpoint cuối đạt 0.932 ± 0.01. KL về 0 ở cuối, và thay đổi từ phút 150 đến cuối chỉ +0.008. Đúng như lý thuyết: LR về 0 thì policy đứng yên.
- Δ so với baseline là +0.081 (SE 0.081), nhưng phần lớn là do baseline_s1 sụp. Bỏ s1 đi thì baseline cuối được 0.931, bằng lr_anneal.
- Ở phút 60, lr_anneal chỉ được 0.876 ± 0.11. Seed 2 tới bước nhảy muộn, ở vòng 129, tức phút 59.
- **Kết luận tạm:** giảm LR không làm policy mạnh hơn, nhưng có thể chặn kiểu sụp ở cuối như baseline_s1. Với 2 seed thì chưa khẳng định được.

## 6. Đối chiếu dự đoán (viết trước khi chạy) với kết quả

| # | dự đoán | thực tế | |
|---|---|---|---|
| 1 | baseline 20 ph ≈ 0.84 | 0.837 | ✓ |
| 2 | baseline 60 ph ≈ 0.87 | 0.909 | ✗ cao hơn |
| 3 | phẳng từ khoảng 90 ph | phẳng từ 60 ph (0.909–0.921) | ~ sớm hơn |
| 4 | cuối ≈ 0.88, từ 120 ph đến cuối trong ±0.02 | 0.851, −0.064 (1 seed sụp; 3 seed còn lại 0.900–0.953) | ✗ |
| 5 | aggr@0.1 tăng từ 0.5 lên 0.6 | từ 0.475 lên 0.75–0.80 | ✗ tăng nhiều hơn |
| 6 | base phẳng 0.92–0.95 | 0.93–0.945 | ✓ |
| 7 | entropy từ 1.75 xuống khoảng 1.3 | từ 1.84 xuống 0.43 | ✗ |
| 8 | lr_anneal bám baseline rồi phẳng hơn | KL về 0, từ 150 ph đến cuối +0.008 | ✓ |
| 9 | lr_anneal cuối hơn baseline +0.01 đến +0.02 | +0.081 (SE 0.081), bằng baseline nếu bỏ s1 | ~ |
| 10 | lr_anneal: độ lệch giữa seed nhỏ hơn | 0.01 so với 0.16 | ✓ (n = 2) |
| 11 | late_mixed60 tụt ngay sau phút 60 | tăng ngay | ✗ |
| 12 | late_mixed60 aggr@0.1 hơn baseline khoảng +0.05 | +0.13 (150 ph), +0.27 (cuối) | ✓ lớn hơn |
| 13 | late_mixed60 gặp base thì không chắc | không đổi | ✓ |
| 14 | late_self60 thấp hơn baseline khoảng 0.05 | −0.086 ở cuối, −0.26 ở 120 ph | ✓ tệ hơn |
| 15 | late_self60 có nhiều ván hết giờ hơn | seed 2 hết giờ 100% | ✓ |
| 16 | late_self60 có thể nhỉnh hơn khi gặp base | s1 0.968 (tốt nhất vòng), s2 0.938 | ~ |
| 17 | big_actor thấp hơn ở mọi mốc thời gian | vượt baseline từ 150 ph | ✗ |
| 18 | big_actor ngang hoặc hơn nếu tính theo vòng | hơn (0.947 so với 0.910) | ✓ |
| 19 | big_actor cắt baseline sau 180 ph | cắt ở khoảng 150 ph | ✗ |

**Tổng: 9 đúng, 3 đúng một phần, 7 sai.** Năm trong bảy lần sai (#2, #5, #7, #17, #19) cùng một kiểu: **mình đánh giá thấp lợi ích của việc train lâu**, vì không lường trước bước nhảy ở khoảng 100 vòng. Các dự đoán về hướng tác động của đối thủ (#12–#15) đều đúng.

## 7. Kết luận và đề xuất

**Cho notebook (60 phút CPU):**
1. **Dùng hết ngân sách và bảo đảm qua được khoảng 130 vòng PPO.**
   - Từ phút 20 đến phút 60, thang tăng +0.07 và aggr@0.1 tăng +0.27. Mức này lớn hơn mọi trick từng thử.
   - Mọi thứ làm tăng số vòng mỗi phút đều đáng làm: bớt việc phụ trong vòng lặp, hoặc dùng GPU nếu có.
2. **Giữ actor nhỏ** trên CPU.
3. **Đưa đối thủ khó vào sau bước nhảy, theo tín hiệu chứ không theo phút cố định.**
   - Ví dụ: khi entropy trung bình trượt xuống dưới 1.0, hoặc từ vòng thứ 110, thêm aggr@0.5 và aggr@0.2 vào cùng Random.
   - Trong 60 phút, việc đổi sẽ rơi vào khoảng phút 45, chỉ còn khoảng 15 phút để học với đối thủ khó. late_mixed60 cần khoảng 30 phút để aggr@0.1 đi từ 0.874 lên 0.921. Vì vậy dự đoán lợi ích chỉ khoảng một nửa: aggr@0.1 khoảng +0.05 đến +0.1 ở phút 60. Cần đo.
4. **Chọn checkpoint để nộp bằng thang heuristic trên `validation_seeds()`**, hoặc dùng SWA. Có 4/12 run mà checkpoint cuối kém checkpoint tốt nhất 0.03–0.35.

**Cho thí nghiệm tiếp theo (vòng 5):**
- **So sánh:** ngân sách 60 phút, mỗi nhánh 6–8 seed. Ba nhánh:
  - baseline;
  - `gated_mixed` (đổi đối thủ khi entropy < 1.0);
  - `gated_mixed` cộng `lr_anneal` trong 60 phút.
  Tổng khoảng 24 run, khoảng 8–9 giờ kể cả đánh giá.
- **Đánh giá bằng thang khó (mục 8):** aggr@0.0, teacher@0.0 và zone@0.0, trên `validation_seeds()`. Dùng thang này cả để chọn checkpoint. Bỏ aggr@0.5 và hold vì chúng không còn phân biệt được gì. 5 heuristic mới đề xuất vẫn chưa cài.
- **Không làm tiếp:**
  - self-play, chừng nào chưa xử lý được lợi thế của bên xanh;
  - dò siêu tham số ở 20 phút, vì đó là pha trước bước nhảy và không đo được chất lượng cuối.
- **Đáng đo lại sau bước nhảy:** các trick có cơ sở lý thuyết rõ mà vòng 1–3 đã đánh giá ở pha sai, ví dụ `team_reward` và `time_penalty`.

## 8. Bổ sung: đấu heuristic không nhiễu và heuristic chưa từng gặp

**Vì sao đo thêm.** Sau phút 20, base và thang cũ gần như không còn tách được các cấu hình.
- Gặp base, hầu hết checkpoint thắng 16/16 ván.
- Điểm 0.94–0.95 là *100% thắng*. Phần còn thiếu so với 1.0 là số quân mình chết: S_B = 0.8·W + 0.2·(k − d + 100)/200.
- Chính heuristic aggressive cầm đỏ cũng thắng base 100%, điểm 0.947 (`new_heuristics/results/matchups.json`).

**Cách đo.** Code ở [round4/heuristic_check/check.py](round4/heuristic_check/check.py), số liệu ở `round4/heuristic_check/results/check.json`. Không dùng base.
- **Bên đỏ:** 18 policy.
  - Checkpoint cuối (phút 180) của 12 run.
  - Checkpoint phút 60 của 4 seed baseline, đúng ngân sách notebook.
  - 2 heuristic cầm đỏ làm mốc.
- **Bên xanh:** 8 đối thủ.
- **Số ván:** 20 ván mỗi cặp, trên cùng các seed 62_000_000 + k (`validation_seeds`). Mọi bên đỏ gặp đúng cùng các ván.
- **Đọc sai số:** sai số của tỉ lệ thắng khoảng ±0.1 cho một run, nên chỉ nên đọc khác biệt lớn.

**Tỉ lệ thắng của bên đỏ** (trung bình theo seed):

| đỏ | aggr@0.1 | aggr@0.05 | **aggr@0.0** | **teacher@0.0** | **zone@0.0** | hold | greenhold | pincer |
|---|---|---|---|---|---|---|---|---|
| heuristic aggressive (lowest) | 0.70 | 0.15 | **0.00** | **0.10** | **0.25** | 1.00 | 0.90 | 1.00 |
| heuristic aggressive (highest) | 0.70 | 0.10 | **0.00** | **0.05** | **0.05** | 1.00 | 0.75 | 1.00 |
| baseline phút 60 (4 seed) | 0.76 | 0.55 | **0.38** | **0.60** | **0.54** | 1.00 | 0.76 | 0.82 |
| baseline phút 180 (4 seed) | 0.61 | 0.43 | 0.20 | 0.46 | 0.56 | 1.00 | 0.69 | 0.71 |
| lr_anneal phút 180 (2) | 0.93 | 0.62 | 0.45 | 0.47 | 0.55 | 1.00 | 0.78 | 0.97 |
| big_actor phút 180 (2) | 0.97 | 0.88 | 0.62 | 0.88 | 0.88 | 1.00 | 0.95 | 0.95 |
| **late_mixed60 phút 180 (2)** | **1.00** | **1.00** | **0.93** | **0.97** | **0.95** | 1.00 | **0.97** | **1.00** |
| late_self60 phút 180 (2) | 0.50 | 0.47 | 0.45 | 0.35 | 0.33 | 0.53 | 0.47 | 0.38 |

**Đối thủ xanh:**
- **aggr@x:** heuristic aggressive (mục tiêu máu thấp nhất), với x% quân đi ngẫu nhiên.
- **teacher:** heuristic aggressive, mục tiêu máu cao nhất.
- **zone:** đánh như aggressive; quân yếu lui về ô xanh để hồi máu.
- **hold:** đứng yên, chỉ đánh khi địch kề bên.
- **greenhold:** chiếm và giữ ô xanh.
- **pincer:** chia hai cánh để kẹp.

Lúc train, chỉ late_mixed60 từng gặp heuristic, và chỉ có aggr@0.5 cùng aggr@0.2.

**Đọc bảng:**
1. **Engine ưu ái bên xanh rất mạnh.**
   - Heuristic đấu chính nó: bên đỏ thắng 0%. Gặp teacher và zone, bên đỏ chỉ thắng 5–25%.
   - Vì vậy so sánh công bằng là *RL cầm đỏ* với *heuristic cầm đỏ*, trên cùng các ván. Không thể đòi RL đỏ thắng 100% một đối thủ mà chính đối thủ đó cầm đỏ cũng thua sạch.
2. **Ở phút 60, MAT-Dec đã mạnh hơn heuristic, nhưng chưa áp đảo được heuristic không nhiễu.**
   - Gặp aggr@0.0, RL thắng 38% so với 0% của heuristic. Gặp teacher: 60% so với 5–10%. Gặp zone: 54% so với 5–25%.
   - Các con số này dao động mạnh giữa seed: 20–65% khi gặp aggr@0.0.
3. **Train lâu hơn với đối thủ khó (late_mixed60) thì thắng 85–100% mọi heuristic.**
   - Kể cả 4 kiểu chưa từng gặp, và kể cả khi cầm bên bất lợi.
   - Phần lợi tổng quát hoá. Giả thuyết "chỉ trong họ aggressive" ở mục 3 là sai.
4. **Hai checkpoint cuối bị sụp:** baseline_s1 và late_self60_s2 thắng 0–10% trước mọi đối thủ trừ hold.
   - Trong khi đó baseline_s1 ở phút 60 vẫn thắng 40–100%.
   - Baseline ở phút 180 trung bình còn *kém hơn* ở phút 60: 0.20 so với 0.38 khi gặp aggr@0.0.
   - Nghĩa là train lâu chỉ với Random không giúp gì thêm, và chọn checkpoint là việc bắt buộc.
5. **hold, pincer, greenhold, aggr@0.1 và base không còn phân biệt được các policy tốt.**
   - Thang để chọn mô hình và đánh giá từ nay nên là **aggr@0.0, teacher@0.0 và zone@0.0**.
