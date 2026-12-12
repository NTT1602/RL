# Vòng 3: 19 trick, kèm lý thuyết

Vòng này thử gần như mọi trick quen thuộc của PPO/MAPPO mà **cắm được vào bài này**. Với mỗi trick, tài liệu ghi:
- nó làm gì;
- lý thuyết phía sau;
- vì sao có thể giúp hoặc hại **ở bài này**;
- dự đoán của mình *trước khi chạy*, để sau đối chiếu cho trung thực.

Code nằm trong `TRICKS3` của [matdec_tricks.py](matdec_tricks.py), mỗi trick được đánh dấu `# [trick: <tên>]`. Kết quả sẽ có ở [round3/RESULTS.md](round3/RESULTS.md).

**Baseline** giống vòng 2: combo vòng 1 (`team_mix` 0.5, `time_coef` 0.005, `critic_every` 4). Lý do: vòng 2 không có gì thắng nó một cách chắc chắn (xem [ANALYSIS2.md](ANALYSIS2.md)). Mỗi cấu hình bên dưới là baseline + **một** thay đổi.

## Quy trình: thêm bước xác nhận

Vòng 2 cho thấy sàng lọc bằng 4 seed rất nhiễu: SE của Δ khoảng 0.045. Thử 19 trick mà **không trick nào có tác dụng thật**, thì trick đứng đầu vẫn có Δ trung bình khoảng +0.08 (kỳ vọng của max 19 biến chuẩn ≈ 1.87 SE). Đó là **winner's curse**: chọn cái tốt nhất trên cùng dữ liệu dùng để đo thì gần như chắc chắn chọn trúng cái gặp may. Vì vậy vòng này có 3 giai đoạn:

1. **Sàng lọc.** 20 cấu hình × seed 1–4, mỗi run 20 phút CPU, 3 run song song (80 run).
2. **Xác nhận.** 3 trick có Δ dương lớn nhất được chạy lại **cùng baseline** trên seed mới 5–8 (16 run). Δ trên seed mới là ước lượng không bị thiên lệch bởi việc chọn.
3. **Ghép.** Chỉ những trick có Δ > 0 ở **cả** seed sàng lọc lẫn seed mới mới được ghép (mỗi nhóm loại trừ lấy một). Combo chạy 6 seed.

Như mọi vòng, việc chọn chỉ dựa vào thang heuristic (Random, aggr@0.5/0.2/0.1). Cột base chỉ để báo cáo.

**Ký hiệu dùng bên dưới:**
- $r_t(\theta) = \pi_\theta(a_t|o_t)/\pi_{\text{old}}(a_t|o_t)$ là tỉ số xác suất;
- $\hat A_t$ là advantage (GAE);
- mục tiêu PPO là $L^{\text{CLIP}} = \mathbb{E}\big[\min(r_t \hat A_t,\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat A_t)\big]$.

---

## A. Tối ưu PPO

### `lr_anneal`: learning rate giảm tuyến tính về 0

**Làm gì:** $\eta(t) = \eta_0 (1 - t/T_{\text{budget}})$ cho cả actor và critic. Ngân sách tính theo thời gian, nên lịch giảm cũng theo thời gian.

**Lý thuyết:**
- SGD với bước cố định không hội tụ về một điểm. Nó dao động trong một "quả bóng nhiễu" có bán kính tỉ lệ với $\eta \sigma^2$, với $\sigma^2$ là phương sai gradient.
- Điều kiện Robbins–Monro ($\sum \eta_t = \infty$, $\sum \eta_t^2 < \infty$) đòi bước phải giảm dần thì mới hội tụ.
- PPO gốc (Schulman et al. 2017) giảm LR tuyến tính trên Atari, và "37 implementation details of PPO" (Huang et al. 2022) coi đây là một chi tiết chuẩn.

**Ở bài này:** chỉ checkpoint **cuối** được đánh giá. Với LR cố định, checkpoint cuối là một điểm ngẫu nhiên trong quả bóng nhiễu, có thể vừa bị một bước cập nhật xấu kéo đi. Giảm LR làm vài phút cuối "đứng yên", nên checkpoint cuối ổn định hơn. Đổi lại, LR trung bình chỉ còn một nửa, nên tổng lượng học ít hơn trong một ngân sách vốn đã ngắn.

**Dự đoán:** Δ ≈ 0, nhưng **độ lệch giữa các seed giảm**.

### `kl_adaptive_lr`: LR actor tự chỉnh theo KL

**Làm gì:** sau mỗi vòng, nếu KL > 2·0.016 thì LR ÷ 1.5; nếu KL < 0.008 thì LR × 1.5, tối đa gấp 5 lần LR gốc. Cách này lấy từ rl_games.

**Lý thuyết:**
- TRPO (Schulman et al. 2015) chứng minh chặn dưới: $J(\pi') \ge L_\pi(\pi') - C \cdot \max_s \mathrm{KL}(\pi \| \pi')$ với $C = 4\epsilon_A\gamma/(1-\gamma)^2$. Cải thiện được đảm bảo chừng nào bước cập nhật nằm trong một *vùng tin cậy* KL.
- PPO thay ràng buộc KL bằng clip, nhưng clip không thật sự giới hạn KL (Engstrom et al. 2020; Wang et al. 2019, "Truly PPO").
- Điều khiển LR theo KL đo được là cách trực tiếp hơn để giữ bước cập nhật "vừa đủ to": KL quá nhỏ thì lãng phí mẫu, quá to thì có nguy cơ sập.

**Ở bài này:**
- KL mỗi vòng chỉ khoảng 0.007, tức bước cập nhật đang dè dặt.
- Vòng 1, `lr_x3` cố định làm một seed sập, nên tăng LR cố định là rủi ro. Bản tự chỉnh này tăng khi an toàn và lùi lại khi KL vọt lên.
- **Phát hiện lúc thử nhanh:** với mục tiêu 0.02, LR tăng một mạch lên ×10 mà KL vẫn đứng ở 0.008–0.01. Nguyên nhân là clip của PPO tự chặn KL; thêm nữa, KL trong log là trung bình qua mọi minibatch của mọi epoch, mà ở epoch đầu KL ≈ 0. Vì thế mục tiêu được hạ xuống 0.016 (cận dưới 0.008, sát KL thực tế) và LR bị chặn ở ×5.

**Dự đoán:** LR sẽ ổn định ở khoảng ×1.5–3. Δ hơi dương, nhưng có nguy cơ một seed sập như `lr_x3`.

### `clip_0.3`: PPO clip ε = 0.3 thay vì 0.2

**Lý thuyết:** khi $r_t$ ra khỏi $[1-\epsilon, 1+\epsilon]$ theo hướng có lợi, clip làm gradient của mẫu đó bằng 0. Vì vậy ε quyết định mỗi vòng policy được phép đi xa bao nhiêu. Có hai lập luận trái ngược nhau:
- **Nên tăng ε:** clipfrac đang là 0.08 và KL nhỏ, nên bước đang dè dặt. Andrychowicz et al. 2021 ("What matters in on-policy RL") khuyên ε ≈ 0.25 làm điểm xuất phát.
- **Nên giảm ε:** bài MAPPO (Yu et al. 2022) thấy trong MARL, ε **nhỏ** hơn thường tốt hơn. Mọi quân cập nhật cùng lúc, nên thay đổi của chính sách *chung* bằng tích các tỉ số $\prod_i r_i$, có thể tới $(1+\epsilon)^N$ dù từng $r_i$ vẫn nằm trong vùng clip. Với 81 quân dùng chung tham số, môi trường mà mỗi quân nhìn thấy (gồm cả đồng đội) thay đổi nhanh hơn nhiều so với ε.

**Dự đoán:** khó đoán, có lẽ ≈ 0. Đây là phép thử xem lập luận nào thắng ở bài này.

### `dual_clip`: dual-clip PPO, c = 3

**Làm gì:** khi $\hat A_t < 0$, mục tiêu bị chặn dưới: $\max(\min(r\hat A, \text{clip}(r)\hat A),\ c\hat A)$.

**Lý thuyết (Ye et al. 2020, AI cho Honor of Kings):** khi $\hat A < 0$ và $r \gg 1$, số hạng $r\hat A$ âm không giới hạn, nên một mẫu có thể tạo gradient cực lớn. Điều này hay xảy ra khi dữ liệu đến từ policy cũ (huấn luyện phân tán, off-policy). Dual-clip chặn ảnh hưởng của những mẫu đó.

**Ở bài này:** dữ liệu hoàn toàn on-policy, mỗi lô chỉ dùng 4 epoch, nên $r$ hiếm khi vượt 3. Trick gần như không làm gì cả.

**Dự đoán:** Δ ≈ 0. Mình cố ý giữ nó như một **đối chứng giả** (placebo): Δ đo được ở đây cho biết mức nhiễu "thuần" của thí nghiệm.

### `ent_0.003`: hệ số entropy 0.003 thay vì 0.01

**Lý thuyết:** mục tiêu thành $J(\pi) + \alpha\, \mathbb{E}[H(\pi(\cdot|o))]$.
- Entropy giữ khám phá, và làm "mặt" tối ưu trơn hơn nên dùng được LR lớn hơn (Ahmed et al. 2019).
- Nhưng nó cũng dời điểm tối ưu sang policy ngẫu nhiên hơn: lời giải tối ưu có dạng $\pi \propto \exp(Q/\alpha)$, nên $\alpha$ càng lớn policy càng phẳng.

**Ở bài này:**
- Sau 20 phút, entropy vẫn khoảng 1.85, so với tối đa ≈ 2.4 (đều trên ~11 hành động hợp lệ). Policy còn rất ngẫu nhiên.
- Lúc đánh giá, hành động được **lấy mẫu**, không phải argmax, nên mọi phần ngẫu nhiên thừa đều thành nước đi phí.
- Vòng 1, `entropy_decay` +0.016 đã gợi ý hướng này.
- Rủi ro: hội tụ sớm vào một chiến thuật chưa tốt.

**Dự đoán:** Δ dương nhỏ, entropy cuối giảm rõ.

### `orth_init`: khởi tạo trực giao, gain √2, cho các trunk

**Lý thuyết:**
- Ma trận trực giao giữ nguyên chuẩn của vector qua mỗi lớp (dynamical isometry, Saxe et al. 2014), nên gradient lúc đầu không nổ cũng không tắt. Gain √2 bù cho ReLU làm tắt một nửa số đơn vị.
- Đây là mặc định của PPO trong baselines/CleanRL. Tuy vậy, Andrychowicz et al. 2021 thấy **lớp ra của policy nhỏ (gain 0.01)** mới là chi tiết quan trọng, vì nó làm policy ban đầu gần đều. Lớp đó code đã có sẵn, và trick này giữ nguyên nó.

**Ở bài này:** lúc thử nhanh, khởi tạo trực giao làm giá trị V ban đầu của critic lớn hơn hẳn (return trung bình 0.18 so với 0). Critic xuất phát với sai số lớn hơn.

**Dự đoán:** Δ ≈ 0.

---

## B. Critic và advantage

### `no_value_clip`: bỏ value clipping

**Lý thuyết:**
- Value clipping lấy từ PPO2 của OpenAI baselines: $L_V = \max\big((V - R)^2, (\text{clip}(V, V_{\text{old}} \pm \epsilon_V) - R)^2\big)$. Đây là "vùng tin cậy" cho critic.
- Engstrom et al. 2020 ("Implementation matters") thấy nó không giúp. Andrychowicz et al. 2021 thấy nó **làm hại**.
- Một vấn đề cụ thể: $\epsilon_V = 0.2$ là ngưỡng tuyệt đối theo đơn vị reward. Khi return nhảy (một lần chết là −1), critic bị cấm theo kịp.

**Dự đoán:** EV tăng, Δ ≈ 0 đến hơi dương.

### `huber_v`: loss critic Huber (δ = 1)

**Lý thuyết:** Huber là bình phương khi $|e| < \delta$ và tuyến tính khi lớn hơn, nên gradient bị chặn ở $\delta$ và mục tiêu ngoại lai không giật critic. MAPPO mặc định dùng Huber.

Về thống kê: MSE ước lượng *trung bình* có điều kiện của return, còn Huber cho một giá trị nằm giữa trung bình và trung vị. Nếu phân phối return lệch (hiếm khi chết, mỗi lần chết là −1), V bị lệch theo, kéo theo advantage lệch. Tức là phương sai giảm, đổi lại bias tăng.

**Dự đoán:** Δ ≈ 0.

### `gamma_0.99`: γ = 0.99 thay vì 0.98

**Lý thuyết:**
- Tầm nhìn hiệu dụng là $1/(1-\gamma)$: 50 bước với 0.98, 100 bước với 0.99.
- Tầm nhìn dài hơn gán công cho những phần thưởng xa hơn, nhưng phương sai của return cũng tăng theo tầm nhìn, và critic phải dự đoán xa hơn.
- Jiang et al. 2015 chỉ ra rằng khi dữ liệu ít, γ *nhỏ hơn* γ thật có thể cho policy tốt hơn: γ đóng vai trò điều chuẩn.
- Shaping tiến gần địch dùng cùng γ ($F = \gamma\Phi' - \Phi$), nên đổi γ vẫn giữ shaping nhất quán.

**Ở bài này:** điểm yếu đã biết là không đuổi kịp quân lẻ. Ngay cả khi gặp Random, độ dài ván (trung vị) của baseline vẫn là 440–500 bước ở 3/4 seed. Săn một quân ở xa cần hơn 50 bước, nên γ lớn hơn có thể giúp.

**Dự đoán:** Δ ≈ 0, có thể ván ngắn hơn.

### `timeout_bootstrap`: hết giờ không phải trạng thái cuối

**Làm gì:** hiện tại, khi ván hết 500 bước, mọi quân còn sống nhận `done = 1`, nên giá trị tương lai bị coi là 0. Trick này bootstrap thay vào đó: $y = r + \gamma V$.

**Lý thuyết (Pardo et al. 2018, "Time limits in RL"):**
- Observation không chứa thời gian. Nếu coi hết giờ là kết thúc thật, cùng một observation sẽ có target "tương lai = 0" ở bước 499 nhưng "tương lai = V" ở bước 100. Với tác tử, môi trường hết còn Markov.
- Critic học một giá trị sai và nhiễu, và lỗi đó lan sang advantage.
- Cách đúng là *partial-episode bootstrapping*.
- Môi trường tự reset nên mất observation cuối. Code dùng $V(s_t)$ thay cho $V(s_{t+1})$; sai số là $\gamma(V(s_{t+1}) - V(s_t))$, rất nhỏ.

**Ở bài này:** ván hết giờ rất thường gặp (xem trên), nên lỗi này không phải hiếm. Môi trường xử thắng thua khi hết giờ theo số quân còn sống, nên hết giờ không phải "trung tính" theo S_B. Nhưng với *reward* thì nó trung tính, nên về mặt RL, bootstrap là đúng.

**Dự đoán:** EV tăng, Δ hơi dương.

---

## C. Lượng dữ liệu mỗi lần cập nhật và tốc độ

Vòng 2 cho thấy phần cập nhật **actor** chiếm khoảng 15 trong 25 giây mỗi vòng. Ba trick dưới đây thay đổi lượng dữ liệu mỗi lần cập nhật, theo ba cách khác nhau.

### `mb64`: minibatch 64 env-step thay vì 32

**Lý thuyết:**
- Nhiễu gradient tỉ lệ với $1/B$.
- Theo McCandlish et al. 2018 ("critical batch size"): dưới $B_{\text{crit}}$, gấp đôi B gần như giảm một nửa số bước cần; trên đó thì lợi ích giảm dần.
- Với số epoch cố định, gấp đôi B làm số bước Adam mỗi vòng giảm một nửa. Adam di chuyển khoảng η mỗi bước bất kể B, nên mỗi vòng policy đi được ít hơn và KL nhỏ hơn.
- Ngược lại, tích chập trên CPU hiệu quả hơn với batch lớn, nên có thể có nhiều vòng hơn.

**Dự đoán:** vòng nhanh hơn một chút, KL giảm, Δ ≈ 0 hoặc âm.

### `agent_frac_0.125`: actor học trên 12.5% quân thay vì 25%

**Lý thuyết:**
- Các quân trong cùng một ván, cùng một bước, nhìn thấy những tình huống rất giống nhau, nên mẫu của chúng tương quan mạnh.
- Cỡ mẫu hiệu dụng là $n_{\text{eff}} = n / (1 + (n-1)\rho)$ (design effect của Kish). Khi ρ lớn, giảm n một nửa gần như không giảm $n_{\text{eff}}$, nhưng giảm một nửa chi phí actor.
- Vòng 1: 100% quân thì Δ = −0.18 (ít vòng hơn). Trick này thử phía ngược lại.

**Dự đoán:** nhiều vòng hơn khoảng 30%, Δ ≈ 0 hoặc dương.

### `rollout_32`: rollout 32 bước thay vì 64

**Lý thuyết:**
- Mỗi mẫu vẫn được dùng 4 epoch, nên tổng số bước gradient trên mỗi mẫu không đổi.
- Thứ thay đổi là policy được cập nhật **thường xuyên gấp đôi**, nên dữ liệu "tươi" hơn (on-policy hơn).
- GAE bị cắt ở cuối rollout và phải bootstrap bằng V. Nhưng tầm hiệu dụng của GAE là $1/(1-\gamma\lambda) \approx 14.5$ bước, nên 32 bước vẫn phủ được khoảng 2 lần tầm đó.
- Cái giá: lô nhỏ hơn làm chuẩn hoá advantage nhiễu hơn, và chi phí cố định mỗi vòng bị trả nhiều lần hơn.
- Khác với `epochs2` của vòng 2: trick đó giảm lượng học trên mỗi mẫu, trick này thì không.

**Dự đoán:** Δ hơi dương.

---

## D. Reward

### `timeout_pen`: phạt 0.5 cho mỗi quân còn sống khi hết giờ

**Lý thuyết (thiết kế reward):**
- Hiện tại, "câu giờ đến hết ván" gần như không bị phạt. Phạt thời gian 0.005/bước, chiết khấu với γ = 0.98, cộng lại chỉ khoảng −0.25.
- Vòng 2 cho thấy policy học được cách né đánh. Phạt khi hết giờ đổi động lực ở khoảng 50 bước cuối (tầm chiết khấu): kết thúc ván bằng cách diệt hết địch trở nên đáng giá.
- Phạt này **không** có dạng potential-based, nên nó *cố ý* thay đổi policy tối ưu.
- Có một điểm tinh tế do quan sát không đầy đủ: tác tử không nhìn thấy thời gian. Với nó, cú phạt là một sự kiện ngẫu nhiên, gắn với các trạng thái thường gặp cuối ván (ít địch, địch tản mát). Vì vậy cú phạt tác động như một tín hiệu "khẩn trương" gắn với những trạng thái đó.

**Rủi ro lệch mục tiêu:**
- S_B tính thắng đầy đủ khi hết giờ mà còn nhiều quân hơn, nên phạt hết giờ có thể đẩy policy vào những pha đánh liều làm mất quân.
- Mức 0.5 được chọn nhỏ hơn phạt chết (−1), để chết vẫn tệ hơn sống đến hết giờ.

**Dự đoán:** ván gặp Random ngắn hơn; Δ không chắc chắn.

### `team_mix_0.25` và `team_mix_0.75`: tìm tỉ lệ trộn reward đội

**Làm gì:** $r_i' = (1-\alpha)\, r_i + \alpha \bar r$, với $\bar r$ là trung bình reward của cả đội.

**Lý thuyết (gán công, Wolpert & Tumer 2002, COIN):** một reward tốt cho từng tác tử cần hai tính chất:
- **factored**, tức đồng hướng với mục tiêu đội: $r_i$ tăng thì mục tiêu đội cũng tăng;
- **learnable/sensitive**, tức phụ thuộc chủ yếu vào hành động của chính quân đó, nên tỉ số tín hiệu/nhiễu cao.

Reward đội thuần thì factored hoàn hảo, nhưng ảnh hưởng của một quân lên trung bình 81 quân chỉ khoảng 1/81. Tín hiệu chìm trong nhiễu từ 80 quân còn lại, nên gradient gần như là nhiễu. Vòng 2, `team_mix1` sập đúng như vậy: entropy đứng yên ở 2.34, KL 0.002.

Reward cá nhân thuần thì dễ học, nhưng không thưởng việc giúp đồng đội (đỡ đòn, chặn đường). Vì vậy phải có một α tối ưu ở giữa. Đã biết: α = 0 → 0.5 cho +0.033 (vòng 1), α = 1.0 cho −0.52 (vòng 2).

Cách "đúng" về lý thuyết là *difference reward* $D_i = G(z) - G(z_{-i})$, tức phần đóng góp riêng của quân i. Nhưng cách này cần phản thực tế (COMA xấp xỉ nó bằng critic Q tập trung). Critic của mình là V, nên không làm được trực tiếp.

**Dự đoán:** 0.25 ≈ baseline; 0.75 thấp hơn rõ.

### `approach_x2`: hệ số shaping "tiến lại gần địch" × 2 (0.05 → 0.1)

**Lý thuyết (Ng, Harada & Russell 1999):**
- Shaping dạng $F(s, s') = \gamma\Phi(s') - \Phi(s)$ không làm đổi policy tối ưu; nó chỉ đổi tốc độ học. Wiewiora 2003 chứng minh điều này tương đương khởi tạo Q bằng Φ.
- Ở đây Φ = số ô địch trong tầm nhìn 13×13 của quân đó.

Có ba lưu ý:
1. Khi quân chết, Φ cuối được đặt về 0, đúng như lý thuyết đòi hỏi. Nhưng khi hết giờ thì Φ cuối vẫn khác 0, nên tính bất biến chỉ gần đúng.
2. Trong đa tác tử, bất biến chỉ đúng với từng quân khi các quân khác giữ nguyên.
3. Với ngân sách hữu hạn và mạng xấp xỉ, hệ số shaping *có* ảnh hưởng đến thứ thực sự học được.

**Ở bài này:** điểm yếu đã đo được từ trước là tỉ lệ tiến về phía địch nhìn thấy chỉ 30–36%, so với 77% của teacher. Shaping mạnh hơn nhắm thẳng vào chỗ đó. Rủi ro là lao lên lẻ tẻ, không cùng đội, rồi bị focus-fire.

**Dự đoán:** Δ hơi dương ở aggr@0.1; base thì không chắc.

---

## E. Đối thủ

### `late_mixed`: Random 10 phút đầu, sau đó Random + aggr@0.5 + aggr@0.2

**Lý thuyết:**
- Curriculum learning (Bengio et al. 2009): học từ dễ đến khó thì nhanh hơn và tổng quát tốt hơn.
- *Primacy bias* (Nikishin et al. 2022): trải nghiệm đầu tiên định hình mạng rất mạnh. Ở đây ta *tận dụng* nó: 10 phút đầu khoá chặt hành vi "cả đội lao lên", rồi mới cho gặp đối thủ biết focus-fire.
- Random vẫn chiếm 1/3 sau khi đổi, để giảm quên (catastrophic forgetting).

**Ở bài này:** đây là phép thử trực tiếp giả thuyết của vòng 2: cái hại nằm ở chỗ gặp đối thủ khó *quá sớm*, chứ không phải ở bản thân đối thủ khó. Sau phút 10, Random đã bị thắng 100% nên không dạy thêm được gì.

**Lưu ý khi đọc:** aggr@0.5 và aggr@0.2 cũng có trong thang đánh giá (trên seed khác). Cột aggr@0.1 và base mới là thước đo công bằng.

**Dự đoán:** tốt hơn `mixed_opp` của vòng 2 rõ rệt. So với baseline thì không chắc.

### `random_hold`: Random + hàng phòng thủ đứng yên (hold@0.2)

**Lý thuyết:**
- Policy học được là *best response* với phân phối đối thủ lúc train. Muốn tổng quát hoá sang đối thủ chưa gặp thì phân phối đó phải đa dạng: đây là ý tưởng của PSRO và population-based training.
- Lanctot et al. 2017 đo được rằng policy train với một đối thủ duy nhất bị overfit vào đối thủ đó (joint-policy correlation).

**Ở bài này:**
- `hold` là một hành vi khác hẳn: đứng thành hàng, chỉ đánh khi địch áp sát (có 20% hành động ngẫu nhiên).
- Muốn phá hàng đó, cả đội phải áp sát cùng lúc. Đây đúng là kỹ năng mà heuristic_study tìm ra là quyết định khi gặp base.
- Khác với aggr, `hold` không đuổi theo, nên không trừng phạt việc khám phá ngay lập tức.
- `hold` không có trong thang đánh giá, nên không có lợi thế "đã gặp đối thủ".
- Rủi ro: hai bên cùng chờ, ván kéo đến hết giờ.

**Dự đoán:** Δ thang ≈ 0, base có thể tăng.

---

## Các nhóm loại trừ khi ghép

Mỗi nhóm chỉ được lấy một trick:
- **Bước cập nhật:** `lr_anneal` / `kl_adaptive_lr` / `clip_0.3`
- **Dữ liệu mỗi lần cập nhật:** `mb64` / `agent_frac_0.125` / `rollout_32`
- **Hết giờ:** `timeout_bootstrap` / `timeout_pen`. Hai trick này mâu thuẫn nhau: một bên coi hết giờ là trung tính, một bên coi là xấu.
- **Reward đội:** `team_mix_0.25` / `team_mix_0.75`
- **Đối thủ:** `late_mixed` / `random_hold`

## Những trick không thử, và vì sao

| trick | lý do |
|---|---|
| actor RNN/GRU (mặc định của MAPPO) | giao diện nộp bài là $(N,13,13,7) \to (N,21)$, không có trạng thái ẩn |
| agent ID, HAPPO, MAT đầy đủ | cần thứ tự hoặc ID của quân, mà lúc đánh giá không có |
| self-imitation learning (Oh et al. 2018) | rất đáng thử: học lại hành động trong những ván mình chơi tốt, $\max(R - V, 0)$. Nhưng cần một buffer return theo từng quân qua nhiều rollout. **Ứng viên tốt nếu bạn muốn tự cài.** |
| COMA (baseline phản thực tế) | cần critic Q theo hành động chung, mà critic ở đây là V |
| PPG (phasic policy gradient) | actor và critic đã tách sẵn; pha phụ tốn thêm thời gian trong ngân sách vốn eo hẹp |
| dừng sớm theo target KL | KL không bao giờ chạm ngưỡng thường dùng (0.01–0.02) |
| chuẩn hoá observation | observation đã nằm trong [0, 1] |
| ValueNorm / PopArt | đã thử ở vòng 1 và 2: trung tính hoặc hại |
| tăng cường dữ liệu bằng đối xứng | đã thử ở ablation ladder (+sym): hại |

## Tài liệu tham khảo

- Schulman et al. 2015, *Trust Region Policy Optimization*.
- Schulman et al. 2017, *Proximal Policy Optimization Algorithms*.
- Engstrom et al. 2020, *Implementation Matters in Deep Policy Gradients*.
- Andrychowicz et al. 2021, *What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study*.
- Huang et al. 2022, *The 37 Implementation Details of Proximal Policy Optimization* (ICLR blog track).
- Yu et al. 2022, *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO).
- Ye et al. 2020, *Mastering Complex Control in MOBA Games with Deep Reinforcement Learning* (dual-clip).
- Wang et al. 2019, *Truly Proximal Policy Optimization*.
- Ahmed et al. 2019, *Understanding the Impact of Entropy on Policy Optimization*.
- Saxe et al. 2014, *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*.
- Pardo et al. 2018, *Time Limits in Reinforcement Learning*.
- Jiang et al. 2015, *The Dependence of Effective Planning Horizon on Model Accuracy*.
- McCandlish et al. 2018, *An Empirical Model of Large-Batch Training*.
- Kish 1965, *Survey Sampling* (design effect).
- Wolpert & Tumer 2002, *Optimal Payoff Functions for Members of Collectives*.
- Foerster et al. 2018, *Counterfactual Multi-Agent Policy Gradients* (COMA).
- Ng, Harada & Russell 1999, *Policy Invariance under Reward Transformations*.
- Wiewiora 2003, *Potential-Based Shaping and Q-Value Initialization are Equivalent*.
- Bengio et al. 2009, *Curriculum Learning*.
- Nikishin et al. 2022, *The Primacy Bias in Deep Reinforcement Learning*.
- Lanctot et al. 2017, *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning* (PSRO).
- Oh et al. 2018, *Self-Imitation Learning*.

## Chạy lại

```bash
ROUND=3 MINUTES=20 CONC=3 EVAL_CONC=4 SEEDS=1,2,3,4 CONFIRM_SEEDS=5,6,7,8 python run_all.py round3/runs   # resumable
ROUND=3 python aggregate.py round3/runs                                       # -> round3/RESULTS.md
ROUND=3 python matdec_tricks.py timeout_bootstrap 1 20 round3/runs            # một cấu hình, một seed
```
