# Phân tích vòng 3

Số liệu đầy đủ ở [round3/RESULTS.md](round3/RESULTS.md). Thiết kế, lý thuyết và dự đoán trước khi chạy nằm ở [ROUND3.md](ROUND3.md). Vòng 3 chạy xong lúc 11:26 ngày 06/12 với 96 run (80 run sàng lọc + 16 run xác nhận). Bước ghép **bị bỏ qua** vì không trick nào qua được bước xác nhận.

**Baseline** vẫn là combo vòng 1 (`team_mix` 0.5, `time_coef` 0.005, `critic_every` 4). Kết quả qua các vòng khá ổn định:

| | Thang | aggr@0.1 | Gặp base |
|---|---|---|---|
| Vòng 1 (6 seed) | 0.831 | – | 0.925 |
| Vòng 2 (4 seed) | 0.838 | – | 0.914 |
| Vòng 3 (8 seed) | 0.847 ± 0.06 | 0.532 | 0.918 ± 0.03 |

## Tóm tắt

1. **Không trick nào qua được bước xác nhận.** Ba trick đứng đầu sàng lọc (+0.04 đến +0.06) đều **thua baseline** khi chạy lại trên seed mới. Gộp cả 8 seed, Δ của chúng là −0.038, +0.003 và −0.010. Không trick nào được ghép, nên **cấu hình đề xuất vẫn là combo vòng 1**.
2. **Trick giả lọt vào top 3.** `dual_clip` được cài vào để đo nhiễu, vì về lý thuyết nó gần như không bao giờ kích hoạt. Ở bước sàng lọc nó vẫn đứng thứ 3 với +0.038, và trên seed mới nó hành xử y như hai trick "thật". Với 4 seed, đứng đầu sàng lọc chủ yếu là may mắn.
3. **Phía gây hại rõ hơn phía có lợi.** `rollout_32` và `late_mixed` giảm khoảng 0.09, và có seed thua hẳn base. Ba trick đổi mặc định tối ưu là `no_value_clip`, `ent_0.003` và `orth_init` đều giảm 0.04–0.05. Không cái nào vượt 2 SE, nhưng tất cả đều đi cùng một hướng là **lệch khỏi mặc định của MAPPO thì hại**.
4. **Mình đoán đúng Δ ≈ 0 cho phần lớn trick, nhưng đoán sai phần lớn cơ chế đi kèm** (EV, entropy, tốc độ, độ dài ván). Ba lần đoán sai rõ nhất đều đoán "dương" mà ra "âm". Chi tiết ở mục 3.
5. **Ở ngân sách 20 phút CPU, việc dò siêu tham số đã chạm trần nhiễu.** Muốn thấy một hiệu ứng +0.03 cần khoảng 30 seed mỗi nhánh (mục 2), nên không đáng làm tiếp theo cách này.

## 1. Bước xác nhận: các trick đứng đầu thoái lui

Thang theo từng seed. Seed 1–4 là sàng lọc, seed 5–8 là xác nhận.

| cấu hình | seed 1–4 | seed 5–8 | TB 1–4 | TB 5–8 | Δ seed mới (SE) |
|---|---|---|---|---|---|
| baseline | 0.801, 0.888, **0.709**, 0.905 | 0.891, 0.852, 0.858, 0.874 | 0.826 | 0.869 | – |
| team_mix_0.25 | 0.911, 0.904, 0.825, 0.895 | 0.798, 0.786, **0.510**, 0.844 | 0.884 | 0.735 | −0.134 (0.076) |
| timeout_bootstrap | 0.853, 0.885, 0.882, 0.862 | 0.811, 0.860, 0.873, 0.774 | 0.870 | 0.830 | −0.039 (0.024) |
| dual_clip | 0.871, 0.877, 0.792, 0.915 | 0.833, 0.714, 0.896, 0.800 | 0.864 | 0.811 | −0.058 (0.039) |

Có hai lý do cộng lại khiến Δ sàng lọc bị thổi phồng:
- **Winner's curse:** chọn 3 cái tốt nhất trong 19 thì chọn trúng những cái gặp may.
- **Baseline gặp xui ở seed 3** (0.709, thấp nhất trong 8 seed của nó). Mọi Δ sàng lọc đều so với trung bình 0.826 này, trong khi ở seed mới baseline đạt 0.869.

**`team_mix_0.25` seed 7 không "cất cánh" được.** Entropy giữ ở 2.1–2.3 suốt 20 phút, trong khi baseline xuống còn 1.75. Policy này thắng Random và aggr@0.5, nhưng gặp aggr@0.2, aggr@0.1 và base thì thua ở cả ba (S_B 0.05), mất 95–98% quân và ván kéo đến hết 500 bước. Đây là kiểu hỏng giống `team_mix1` ở vòng 2, chỉ nhẹ hơn. Có thể reward đội ít hơn làm tín hiệu "cùng tiến lên" yếu đi, nhưng với một seed thì chưa khẳng định được.

**Lưu ý về điều kiện chạy.** Từ khoảng 9h05 sáng máy chậm hơn khoảng 30% (mình không biết nguyên nhân). Các run seed 6–8 vì vậy chỉ chạy được 30–37 vòng PPO, so với khoảng 50 ở bước sàng lọc. Điều này không làm lệch kết luận, vì:
- bốn cấu hình chạy xen kẽ nhau nên chịu chậm như nhau;
- baseline vẫn đạt 0.869 ở điều kiện đó;
- ở lượt đầu tiên (baseline, `team_mix_0.25` và `timeout_bootstrap` seed 5, chạy lúc máy còn nhanh, 47–49 vòng), baseline đạt 0.891 còn hai trick chỉ 0.798 và 0.811;
- `dual_clip_s8` chạy một mình ở cuối nên được 73 vòng, mà vẫn chỉ đạt 0.800.

## 2. Nhiễu lớn đến đâu, và cần bao nhiêu seed

- Độ lệch chuẩn của thang giữa các seed của baseline là σ ≈ 0.06 (8 seed).
- Phân phối có **đuôi nặng**. Thỉnh thoảng một seed hỏng hẳn: trong cả vòng có 9 run thua base dưới 0.8, rải ở 7 trick.
- Baseline, `timeout_bootstrap` và `dual_clip` không seed nào thua base dưới 0.87 (8/8 seed mỗi cấu hình).

Muốn |Δ| > 2·SE, cần SE(Δ) = σ·√(2/n) ≤ Δ/2, tức n ≥ 8σ²/Δ² seed **mỗi nhánh**:

| hiệu ứng muốn thấy | seed mỗi nhánh | thời gian CPU (3 run song song, cả hai nhánh) |
|---|---|---|
| ±0.10 | 3 | khoảng 40 phút |
| ±0.05 | 12 | khoảng 2.7 giờ |
| ±0.03 | 32 | khoảng 7 giờ |

Mọi trick "có lợi" từ trước đến nay đều ở cỡ +0.03. Kiểm chứng *mỗi* trick như vậy cần khoảng 7 giờ CPU, nên vòng sau không nên thử 19 trick × 4 seed nữa. Nếu muốn kiểm một trick cụ thể, nên dồn seed cho chính trick đó. Trick giả (`dual_clip`) và bước xác nhận là hai công cụ đáng giữ khi viết báo cáo: chúng cho thấy kết luận không phải do chọn lọc.

## 3. Đối chiếu dự đoán (viết trước khi chạy) với kết quả

Δ là Δ sàng lọc (seed 1–4), trừ ba trick có xác nhận dùng Δ gộp 8 seed.

| trick | dự đoán | kết quả | đánh giá |
|---|---|---|---|
| lr_anneal | Δ ≈ 0, độ lệch seed giảm | +0.015; KL 0.005 | đúng về Δ |
| kl_adaptive_lr | LR ổn định ở ×1.5–3, Δ hơi dương | **LR chạm trần ×5 ở cả 4 seed**, KL chỉ 0.0087; Δ +0.012; một seed gặp base 0.78 | sai cơ chế |
| clip_0.3 | ≈ 0 | −0.003, KL tăng gấp đôi (0.0135) | đúng |
| dual_clip (trick giả) | ≈ 0 | sàng lọc +0.038, seed mới −0.058, gộp −0.010 | đúng (sau xác nhận) |
| ent_0.003 | Δ hơi dương, entropy giảm rõ | **−0.054; entropy cuối 1.75, bằng baseline** | sai |
| orth_init | ≈ 0 | −0.036; một seed thua base (0.269) | hơi sai |
| no_value_clip | EV tăng, Δ từ 0 đến hơi dương | **EV 0.26 ± 0.5** (critic hỏng ở 1 seed), Δ −0.053 | sai |
| huber_v | ≈ 0 | +0.014 | đúng |
| gamma_0.99 | ≈ 0, có thể ván ngắn hơn | +0.035; ván gặp Random không ngắn hơn (398 so với 378 bước) | đúng về Δ |
| timeout_bootstrap | EV tăng, Δ hơi dương | EV **giảm** (0.71 so với 0.84); Δ gộp +0.003 | sai |
| mb64 | vòng nhanh hơn, KL giảm, Δ ≈ 0 hoặc âm | **ít vòng hơn** (47 so với 52), KL 0.0059, Δ −0.005 | đúng một nửa |
| agent_frac_0.125 | thêm khoảng 30% vòng, Δ ≈ 0 hoặc dương | thêm 23% vòng, Δ −0.028 | đúng về tốc độ |
| rollout_32 | Δ hơi dương | **−0.091**, 2/4 seed thua base (0.447, 0.658) | sai |
| timeout_pen | ván gặp Random ngắn hơn | không ngắn hơn (422 so với 378 bước); +0.018 | sai |
| team_mix_0.25 | ≈ baseline | sàng lọc +0.058, seed mới −0.134, gộp −0.038 | đúng (sau xác nhận) |
| team_mix_0.75 | thấp hơn rõ | −0.019 | sai về mức độ |
| approach_x2 | hơi dương ở aggr@0.1 | aggr@0.1 0.463 so với 0.475 | sai |
| late_mixed | tốt hơn hẳn `mixed_opp` vòng 2 | −0.093 so với −0.141; một seed gặp base chỉ 0.062 | đúng một phần |
| random_hold | Δ ≈ 0, base có thể tăng | +0.010, base 0.913 so với 0.918 | đúng về Δ |

Mình đoán đúng "≈ 0" khá nhiều, nhưng đó là phần dễ đoán. Các dự đoán về **cơ chế** thì sai nhiều hơn đúng.

## 4. Học được gì về cơ chế (dù Δ không có ý nghĩa thống kê)

**Bước cập nhật bị clip giới hạn, không phải LR.**
- `kl_adaptive_lr` đẩy LR actor lên ×5 mà KL chỉ tăng từ 0.007 lên 0.0087.
- `clip_0.3` thì làm KL gấp đôi ngay.
- Lý do: khi tỉ số $r_t$ ra khỏi $[1-\epsilon, 1+\epsilon]$, gradient của mẫu đó bằng 0. LR lớn hơn chỉ làm mẫu chạm biên sớm hơn, không đi xa hơn được.
- Tuy vậy, bước lớn hơn (dù qua LR hay qua clip) **không làm policy tốt hơn**. Bài này không bị giới hạn bởi kích thước bước.

**Hệ số entropy không quyết định entropy cuối.**
- `ent_0.003` kết thúc ở entropy 1.75, đúng bằng baseline (hệ số 0.01).
- Entropy giảm là do policy gradient, còn bonus 0.01 quá nhỏ để giữ lại.
- Dù vậy thang lại thấp hơn 0.054. Có thể bonus vẫn có tác dụng ở giai đoạn đầu, nhưng mình không đo được điều này.

**Value clipping đang bảo vệ critic.** Bỏ nó (`no_value_clip`) làm EV của một seed sập và thang giảm. Kết quả này ngược với Andrychowicz et al. (2021), vốn thấy value clipping trung tính hoặc hại. Giải thích hợp lý nhất: critic transformer ở đây chỉ học mỗi 4 vòng (`critic_every 4`), nên mỗi lần học là một bước lớn, và clip chặn bước đó lại. Huber (`huber_v`) thì trung tính.

**EV cao không có nghĩa policy tốt (lặp lại vòng 2).**

| cấu hình | EV | thang |
|---|---|---|
| team_mix_0.75 | 0.89 (cao nhất) | dưới baseline |
| team_mix_0.25 | 0.54 | đứng đầu sàng lọc |
| timeout_bootstrap | 0.71 | đứng thứ hai sàng lọc |

Nhận xét thêm:
- Reward cá nhân khó đoán hơn cho một critic nhìn cả đội, nên EV thấp hơn mà không ảnh hưởng gì.
- `timeout_bootstrap` làm EV giảm vì target ở các bước hết giờ không còn là số 0 cố định mà là $V$ của chính critic, một target di động.

**Ít dữ liệu hơn mỗi lần cập nhật thì hại, dù được nhiều vòng hơn.** Bằng chứng qua hai vòng:

| cấu hình | số vòng | thay đổi dữ liệu mỗi vòng | Δ |
|---|---|---|---|
| rollout_32 | gấp đôi (102) | còn một nửa | −0.091 |
| agent_frac_0.125 | +23% | ít mẫu actor hơn | −0.028 |
| epochs2 (vòng 2) | +57% | (ít epoch hơn) | −0.059 |

`rollout_32` còn có thêm thiên lệch:
- Ván kéo dài 60–500 bước.
- Với rollout 32 bước, phần lớn advantage phải bootstrap từ $V$ thay vì dùng return thật.
- Phần thưởng hạ địch ở xa hơn 32 bước chỉ còn được truyền qua critic.

**Đối thủ khó hơn luôn hại, kể cả khi vào muộn.** `late_mixed` cho 10 phút đầu chỉ gặp Random, sau đó mới thêm aggr@0.5 và aggr@0.2. Kết quả vẫn −0.093, và một seed gần như thua trắng base. Cộng với vòng 2 (`mixed_opp`, `curriculum_fast`, `anchored_self_play`), đã có **4/4 cấu hình** đối thủ khó hơn đều làm thang giảm. Ngược lại, `random_hold` (thêm đối thủ đứng yên) thì vô hại.

**Ván gặp Random thường kéo dài đến 300–500 bước.** Đa số policy không dọn sạch được Random, nhưng điểm S_B gặp Random vẫn khoảng 1.0 (thắng theo số quân còn sống), nên không mất điểm. Phạt hết giờ (`timeout_pen`) cũng không làm ván ngắn lại.

## 5. Kết luận sau 3 vòng và đề xuất

**Cấu hình đề xuất cho MAT-Dec: combo vòng 1**, tức `team_mix` 0.5, `time_coef` 0.005, `critic_every` 4, các tham số khác để mặc định. Trên 8 seed của vòng 3:
- thang 0.847 ± 0.06;
- aggr@0.1 0.53;
- gặp base 0.918 ± 0.03, thắng base 98% số ván;
- không seed nào thua base dưới 0.87.

Ba vòng đã thử khoảng 40 trick. Chỉ ba trick của combo vòng 1 được giữ. Từng trick riêng lẻ của combo đó cũng không có ý nghĩa thống kê, nhưng combo lặp lại ổn định qua 3 vòng (0.831 / 0.838 / 0.847).

Nếu làm tiếp, mình đề xuất theo thứ tự:
1. **Dừng dò siêu tham số ở 20 phút CPU.** Lý do ở mục 2: các hiệu ứng cỡ +0.03 cần khoảng 7 giờ cho mỗi so sánh.
2. **Chạy baseline với ngân sách thật của notebook (60 phút)**, khoảng 3 seed. Đây là câu hỏi đáng giá nhất còn lại: thêm thời gian có làm thang và aggr@0.1 tăng không, hay MAT-Dec đã bão hoà sau khoảng 50 vòng? Kết quả quyết định nên đầu tư vào tính toán hay vào thuật toán.
3. **Thử ý tưởng thay đổi cấu trúc thay vì siêu tham số.** Ứng viên tốt nhất trong danh sách "không thử" của [ROUND3.md](ROUND3.md) là self-imitation learning. aggr@0.1 (0.53) là bậc yếu nhất của thang, nên đó là chỗ còn dư địa.
4. **Cho báo cáo môn học:** phương pháp sàng lọc, xác nhận trên seed mới và trick giả là một phát hiện kỹ thuật có giá trị riêng. Nó giải thích vì sao nhiều trick "có lợi" trong các bài báo không tái hiện được ở ngân sách nhỏ.
