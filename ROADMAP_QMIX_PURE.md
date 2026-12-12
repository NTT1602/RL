# Lộ trình cải tiến Pure-RL QMIX (Value-Based MARL) mô phỏng theo tiến trình MAT-Dec

Tài liệu này trình bày **từng bước cải tiến có kiểm chứng (Bước 0 → Bước 8)** để đi từ baseline Value-Based (`VDN`) của khoá học đến phiên bản hoàn chỉnh **[A_value_based_qmix_pure.ipynb](A_value_based_qmix_pure.ipynb)** (100% Pure Value-Based RL: Standard QMIX + Individual Double-Dueling 5-Step DQN, **không** dùng bắt chước DAgger/BC, **không** dùng KL-anchor, **không** dùng trọng số ngoài).

Mục tiêu của tài liệu là để thành viên phụ trách nhánh **Value-Based (Subtask A)** có thể:
1. Hiểu chính xác **tại sao mỗi thành phần tồn tại** (ánh xạ 1-1 với lộ trình mà nhánh Policy-Based MAT-Dec đã đi qua).
2. **Tái hiện và chạy bảng ablation từng bước (Q0 → Q8)** trên máy local / Kaggle để đưa vào báo cáo kỹ thuật.

> **Lưu ý trung thực:** Các bài học thành phần (ActionMask, throughput 8 env song song, mạng gọn `32ch/128h`, bước nhảy pha, `combo1` shaping, lịch đối thủ có cổng, tránh `symmetric=True` & tránh thả đối thủ mạnh quá sớm) được đúc kết từ số liệu đo thật của >300 run trên MAT-Dec và các bản QMIX/PR-SQL trước đó. Tuy nhiên, **tổ hợp cuối trong `A_value_based_qmix_pure.ipynb` chưa chạy train thật trên Kaggle GPU** nên hiệu năng H7 cuối cùng cần được đo và xác nhận lại qua bảng ablation bên dưới.

---

## 0. Quy tắc bắt buộc & Thước đo chung

### 0.1 Luật thi bất biến
| Hạng mục | Quy định |
|---|---|
| Ngân sách huấn luyện | Tổng thời gian train **Hard + Easy ≤ 60 phút** trên Kaggle GPU (đặt `46 + 8 = 54 ≤ 55` phút để chừa vùng đệm). Đánh giá không tính vào ngân sách. |
| Quan sát & Export | Policy xuất ra phải là TorchScript `(N, 13, 13, 7) -> (N, 21)` logits, **chỉ dùng quan sát cục bộ** lúc suy luận. Global state chỉ dùng cho `QMixer` lúc train (CTDE). |
| **`base_policy` của staff** | **CHỈ dùng để đánh giá/báo cáo (Section 9).** Tuyệt đối không dùng làm đối thủ train, teacher, đối thủ validation, hay tiêu chí chọn checkpoint/biến thể. |
| Seed đánh giá | Không bao giờ tune siêu tham số hay chọn checkpoint trên `EVAL_SEED = 2026_12_16`. Validation dùng dải seed riêng (`41_000_000+`), đánh giá H7 dùng `64_000_000`. |
| Đối thủ held-out | Giữ **`hedgehog`** và **`zoneeco`** hoàn toàn ngoài quá trình train và validation để đo khả năng tổng quát hoá. |
| Trọng số | 100% train từ đầu trong notebook (không nạp checkpoint Policy-Based hay trọng số ngoài). |

### 0.2 Thước đo đánh giá (không bị bão hoà)
Điểm một ván theo công thức Subtask B (`sb_term` ∈ `[0, 1]`):

$$\mathrm{sb\_term} = 0.8 \cdot (W + 0.5 D) + 0.2 \cdot \frac{\text{kill\%} - \text{death\%} + 100}{200}$$

Vì `base_policy` dễ bị bão hoà ở mức thắng 100%, mọi quyết định **giữ hay bỏ** một bước cải tiến phải dựa trên bộ 7 heuristic (**H7**, map Hard, ta cầm red, 20 ván/đối thủ, seed `64_000_000`):
1. `aggr@0.1`, `teacher` (`aggr@0.0`)
2. 3 heuristic mạnh có trong lịch train: `commander`, `crescent`, `lanchester`
3. 2 heuristic mạnh **held-out**: `hedgehog`, `zoneeco`

**Tiêu chí đạt cho mỗi bước:**
- Tăng **H7** trung bình trên **≥ 2–3 seed** (`SEED_OFF = 0, 1000, 2000`).
- Độ dài trận trung bình gặp **`Random` < 150 bước** và gặp **`hedgehog` < 150 bước** (không học lối đánh câu giờ 500 bước).

---

## 1. Bảng ánh xạ lộ trình: MAT-Dec (Policy-Based) ↔ Pure-RL QMIX (Value-Based)

| Bước | Phía MAT-Dec (Policy-Based đã đi) | Phía Pure-RL QMIX (Value-Based tương ứng) | Mục tiêu chính của bước |
|---|---|---|---|
| **Bước 0** | Starter `MAPPO` (1 env, không mask, đấu Random) | Starter `VDN` (1 env, không mask, đấu Random) | Mốc đối chiếu gốc (`H7 ~ 0.05`) |
| **Bước 1** | `ActionMask` cục bộ trong Actor | `ActionMask` cục bộ trong `AgentQ` + `QToLogits` | Loại hành động bất hợp lệ → bước nhảy lớn nhất |
| **Bước 2** | `ParallelEnvs` (8 env `fork`) + `approach_coef` | `ParallelQMixEnvs` (8 env `fork`, pool state trong worker) + `approach_coef` | Tăng tốc thu mẫu 6–8× + tự biết áp sát địch |
| **Bước 3** | Actor CNN gọn `32ch/128h` (nhánh `3×3` + `6×6`) | Dueling `AgentQ` gọn `32ch/128h` (tắt VFlip double-forward) | Tối ưu biểu diễn cận chiến/tầm xa + gấp đôi tốc độ |
| **Bước 4** | `TransformerCritic` tập trung (CTDE) | Standard `QMixer` (`1/N` scaling) + Hybrid `0.5 IQL + 0.5 QMIX` | Phân rã giá trị đội chuẩn IGM, ổn định trên 81 quân |
| **Bước 5** | PPO ổn định (`GAE`, `clip`, `value_clip`, `agent_frac`) | Double-DQN + 5-Step Ring Buffer (`float16`) + Smooth L1 + Polyak `tau=0.005` + Cosine LR | Khử overestimation & giữ off-policy ổn định không cần BC |
| **Bước 6** | Reward `combo1` (`team_mix=0.5`, `time_coef=0.005`) + chống đứng nhìn | `combo1` + `etax_coef=0.012` (phạt theo địch còn sống) + zone/win bonus | Học vì đội, đánh nhanh dứt điểm, phá thế giằng co |
| **Bước 7** | Cổng entropy `< 1` → thêm heuristic / lịch `commander` giảm noise | Cổng Stage 0 (`Random + aggr@0.5`) → Stage 1 lịch giảm noise kiểu MAPPO + PFSP (`commander/bastion/crescent/lanchester`) | Vượt bước chuyển pha an toàn rồi leo lên đội hình mạnh |
| **Bước 8** | Chọn snapshot tốt nhất + export tối ưu | Validation song song 4 env (5 đối thủ hợp lệ) + chọn `T ∈ {0.0, 0.05, 0.15}` + Transfer Hard → Easy | Chống sụp cuối run, tối ưu phân bổ `46 + 8` phút |

---

## 2. Chi tiết từng bước cải tiến (Q0 → Q8) để mô phỏng lại

Mỗi bước dưới đây được thiết kế theo kiểu **cộng dồn (cumulative ablation)**: bắt đầu từ `Q0` và bật lần lượt từng thành phần đến `Q8` (= `A_value_based_qmix_pure.ipynb`).

---

### Bước 0 (`Q0`): Baseline khởi điểm (VDN của starter kit)
- **Thiết kế:** 1 môi trường đơn, mạng CNN thường không mask, thuật toán VDN (`Q_tot = sum Q_i`), chỉ đấu `RandomPolicy`, 1-step TD.
- **Vấn đề:** Quân đánh vào ô trống liên tục (chịu `attack_penalty`), đâm vào tường/đồng đội, thu mẫu cực chậm (~1 env), gần như không học được chiến thuật.
- **Mốc tham chiếu đã biết:** `base` rất thấp (`0.01–0.11`), `H7 ~ 0.06`.

---

### Bước 1 (`Q1`): Tích hợp `ActionMask` cục bộ vào `AgentQ` và Exploration
- **Vấn đề ở Q0:** 21 hành động nhưng ở phần lớn trạng thái không có địch kề bên (8 hành động tấn công đều vô nghĩa) và nhiều ô di chuyển bị chặn. Pure Q-learning mất hàng chục nghìn bước chỉ để học không đánh gió.
- **Thay đổi cụ thể (trong Cell 5 `ActionMask` & Cell 6 `train_one_setting`):**
  - Tính mask trực tiếp từ obs `(N, 13, 13, 7)` bên trong `nn.Module`:
    - `move_ok`: ô đích không có vật cản (`ch 0`), không có đồng đội (`ch 1`), không có địch (`ch 3`); riêng `STAY` luôn hợp lệ.
    - `attack_ok`: ô tấn công kề có địch (`ch 3 > 0`).
  - Áp mask `-1e9` vào cả:
    1. Hành động tham lam (`argmax`) khi thu mẫu và khi tính `next_act` của Double-DQN.
    2. **Exploration `epsilon-greedy` chỉ random trên các hành động hợp lệ** (không bao giờ chọn hành động bất hợp lệ).
    3. **Dueling mean-centering chỉ tính trung bình trên các hành động hợp lệ**:
       $$Q(o, a) = V(o) + \left(A(o, a) - \frac{\sum_{a' \in \mathcal{A}_{\text{ok}}} A(o, a')}{|\mathcal{A}_{\text{ok}}|}\right)$$
- **Dấu hiệu chạy đúng:** Ngay từ các bước đầu, không còn hành động đánh gió; tỷ lệ thắng `Random` tăng vọt lên >90% nhanh hơn nhiều lần.

---

### Bước 2 (`Q2`): Song song hoá 8 môi trường (`fork`) + `approach_coef` Shaping
- **Vấn đề ở Q1 (và ở `value-based-baseline (16)`):**
  - Chạy 1 env tuần tự trên Kaggle T4 trong 48 phút chỉ thu được ~`50,000` env-steps (chưa kịp vượt pha khó).
  - Không có teacher BC, ở map rộng 45×45 quân dễ đi lạc, không tìm thấy địch để nhận thưởng giao tranh.
- **Thay đổi cụ thể:**
  - `ParallelQMixEnvs(n_envs=8)` dùng `mp.get_context("fork")` (fallback `"spawn"` nếu Windows) — mỗi env chạy ở 1 process riêng; gửi action cho cả 8 env rồi mới nhận kết quả.
  - Tính `extract_global_state_np(..., grid=4)` (nén `4×4×7 + 2 = 114` chiều, `float16`) **ngay trong worker** để giảm dữ liệu truyền qua Pipe từ ~56 KB xuống ~228 bytes/bước.
  - Thêm shaping tiềm năng tiếp cận địch (giống Bước 2 MAT-Dec):
    $$r_{\text{approach}} = 0.05 \cdot (\gamma \Phi(o') - \Phi(o)), \quad \Phi(o) = \sum \text{số địch nhìn thấy trong ô } 13\times 13$$
- **Dấu hiệu chạy đúng:** Throughput trên Kaggle T4 tăng ~6–8× (đạt ~`250k–350k+` env-steps trong 46 phút thay vì `50k`); độ dài ván gặp `Random` giảm mạnh từ 350–500 xuống < 150 bước.

---

### Bước 3 (`Q3`): Kiến trúc `AgentQ` gọn `32ch/128h` (2 nhánh cận chiến/bao quát) + Dueling, TẮT VFlip double-forward
- **Vấn đề:**
  - Ở `value-based-baseline (16)`, dùng `64ch/256h` + `symmetric=True` (forward 2 lần cho cả `obs` và `obs.flip(1)`) làm **tốc độ giảm hơn một nửa**.
  - Cả ablation MAT-Dec (`big_actor`: H7 tụt từ `0.78` xuống `0.685`) lẫn ablation PR-SQL (`Q6`: throughput giảm từ `80k` xuống `35k`) đều chứng minh: trong ngân sách 60 phút, mạng gọn nhanh hơn thắng tuyệt đối.
- **Thay đổi cụ thể (Cell 5 `Trunk` & `AgentQ`):**
  - `Trunk(channels=32, hidden=128)`:
    - 2 lớp `Conv2d(3x3, pad=1)` lấy trích xuất chi tiết.
    - Nhánh `near`: cắt vùng `3×3` quanh tâm `[5:8, 5:8]` (8 ô cận chiến + bản thân).
    - Nhánh `far`: `Conv2d(stride=2)` ra bản đồ `6×6` bao quát tầm nhìn.
    - Ghép `[far, near]` → `Linear(1440, 128) -> LayerNorm -> ReLU`.
  - Dueling Head với `adv_head` khởi tạo trực giao nhỏ (`gain=0.01`, bias `0`) giúp ban đầu mọi hành động hợp lệ cân bằng.
  - **Không** chạy VFlip trong `AgentQ.forward()`; thay vào đó đưa tính đối xứng lên-xuống sang `VFlipPolicy` bọc đối thủ (miễn phí 100% tốc độ!).

---

### Bước 4 (`Q4`): Standard QMIX (`QMixer`) + Hybrid `0.5 IQL + 0.5 QMIX`
- **Vấn đề:**
  - Thuần VDN (`Q_tot = sum Q_i`) không biểu diễn được tương tác phi tuyến theo trạng thái toàn cục; ngược lại thuần QMIX (`iql_coef = 0.0`) trên 81 quân bị loãng gradient `1/81` ở từng quân (vì 1 scalar loss chia cho 81 tác tử).
  - Bỏ qua `AttentionQMixer` để giữ tốc độ update cao nhất và kiến trúc chuẩn bài báo Rashid et al. (2018).
- **Thay đổi cụ thể (Cell 5 `QMixer` & Cell 6 loss):**
  - `QMixer(n_agents=81, state_dim=114, embed_dim=32, hyper_hidden=64)` chuẩn hoá đầu vào `(agent_q * alive_mask) / 81.0`, trọng số dương bằng `torch.abs(...)` → đảm bảo đúng tính đơn điệu IGM ($\partial Q_{\text{tot}} / \partial Q_i \ge 0$).
  - Loss kết hợp 50/50 giữa mục tiêu đội (`QMIX`) và mục tiêu cá nhân (`IQL`):
    $$\mathcal{L} = 0.5 \cdot \mathcal{L}_{\text{IQL}}(\text{alive-masked}) + 0.5 \cdot \mathcal{L}_{\text{QMIX}}$$
  - `IQL` cung cấp tín hiệu gradient dày đặc, trực tiếp cho từng quân; `QMIX` điều chỉnh phối hợp cấp toàn đội dựa trên global state.

---

### Bước 5 (`Q5`): Cốt lõi Off-Policy ổn định (Pure RL không cần BC/KL-Anchor)
- **Vấn đề:** Khi bỏ hoàn toàn DAgger/BC và KL-anchor, off-policy Q-learning trên 81 quân rất dễ bị **overestimation (Q nổ)**, **sai biên giới hết ván**, hoặc **sập cuối run**.
- **Thay đổi cụ thể (Cell 6 `ParallelQMixReplayBuffer` & vòng lặp update):**
  - **Double-DQN:** Dùng mạng `online` (đã mask) chọn `next_act`, dùng mạng `target` đánh giá giá trị `next_q` và `target_mixer` đánh giá `next_q_tot`.
  - **5-Step Return (`n_step = 5`)** lưu theo ring buffer riêng cho từng env (`8 × 3,000 = 24,000` bước `float16`, tốn ~4.6 GB RAM):
    - Tách riêng cờ `agent_done` (cắt bootstrap cá nhân ngay khi quân chết hoặc hết ván) và `ep_done` (cắt bootstrap đội khi hết ván).
    - Tính `next_alive`, `on_red`, `wounded_green` **trước khi env auto-reset** để không bao giờ trộn obs của ván mới vào reward ván cũ.
  - **Smooth L1 (Huber) Loss** + `grad_clip = 5.0` + **Polyak Target mượt (`target_tau = 0.005`)** + **Cosine LR (`3e-4 -> 5e-5`)**.
  - **Tỉ lệ cập nhật cân bằng:** `train_every = 4` vector steps (32 env steps) thực hiện `updates_per_train = 2` lần cập nhật `batch_size = 32` (mỗi lần 2,592 mẫu agent).
  - **Tuyệt đối không dùng Boltzmann `T = 1.0` trên Q-value** (lỗi đã phá hỏng notebook `qmix_matdec_warmstart`); dùng **`epsilon-greedy` trên hành động hợp lệ**.

---

### Bước 6 (`Q6`): Reward Shaping `combo1` (MAT-Dec) + Phạt thời gian thực theo địch còn sống (`etax`)
- **Vấn đề:**
  - Nếu `dead_penalty` quá gắt (như `-5.0` ở bản 16), quân sợ chết và đứng nhìn khi gặp đối thủ phòng ngự.
  - Nếu chỉ có `time_coef = 0.005` (ở $\gamma=0.98$, giá trị đứng im vô hạn chỉ là `-0.005 / 0.02 = -0.25`, rẻ gấp 4 lần `dead_penalty = -1.0`), policy rất dễ rơi vào trạng thái giằng co 500 bước.
- **Thay đổi cụ thể (Cell 6 `compute_shaped_rewards_batch`):**
  1. `reward_args = dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02)` (chuẩn MAT-Dec).
  2. `team_mix = 0.5`: nửa thưởng cá nhân + nửa trung bình thưởng của các quân đỏ còn sống trong cùng env → quân học hy sinh hợp lý vì đội.
  3. **Phạt thời gian + phạt địch còn sống theo thời gian thực (`etax_coef = 0.012`):**
     $$r_t \leftarrow r_t - \left(0.005 + 0.012 \cdot \frac{\text{blue\_alive}_t}{81}\right) \cdot \text{alive}_t$$
     - Khi còn 81 địch, đứng nhìn tốn `-(0.005 + 0.012) / 0.02 = -0.85` (đủ đau để ép tiến công, đồng thời chưa vượt quá `-1.0` nên tránh bẫy tự sát để thoát phạt).
     - Mỗi quân địch bị hạ làm giảm phạt ngay lập tức ở tất cả các bước còn lại; `0.005` đảm bảo dọn nốt 1–3 quân lẻ cuối trận.
  4. Trên Hard: phạt đứng vùng đỏ (`-0.02`), thưởng hồi máu vùng xanh khi HP < 0.6 (`+0.02`), và thưởng/phạt thắng thua cuối ván (`±0.5`).

---

### Bước 7 (`Q7`): Cổng bước chuyển pha (Stage 0) + Lịch đối thủ mượt kiểu MAPPO + PFSP (Stage 1)
- **Vấn đề (bài học đắt giá nhất của cả MAT-Dec và PR-SQL):**
  - Chỉ đánh `Random` → thắng `base` 93% nhưng `H7 = 0.06` (thua mọi heuristic).
  - Đưa đối thủ mạnh (`commander@0.0`, `crescent@0.0`, PFSP đầy đủ) vào **quá sớm trước bước chuyển pha** → Pure RL sụp hẳn (`Q3` tụt `base` từ `0.765` về `0.006`).
  - Chỉ đánh `commander` (tự lao vào mình) → dễ học đứng thủ chờ địch lao vào, kéo dài 500 bước khi gặp `hedgehog`.
- **Thay đổi cụ thể (Cell 6 `GatedMappoPFSPLeague`):**
  - **Stage 0 (Vượt bước chuyển pha — Pure RL an toàn):**
    - Đối thủ: `75% Random + 25% aggr@0.5`.
    - Exploration: `epsilon` giảm `0.40 -> 0.15` trong `gate_min_steps = 16,000` bước đầu.
    - Điều kiện mở cổng: `env_steps >= 16,000` VÀ `win20 >= 85%` VÀ `death20 <= 35%` (hoặc fallback an toàn ở `15%` ngân sách ≈ 6.5 phút để không bao giờ bị kẹt).
  - **Stage 1 (Lịch tăng độ khó mượt sau cổng, `p_curr ∈ [0, 1]`):**
    - Exploration: `epsilon` giảm `0.15 -> 0.02` trong 70% pha sau.
    - **Giảm nhiễu tuyến tính kiểu MAPPO v16:** `noise: 0.40 -> 0.12` (ở `p_curr = 0.35`) `-> 0.00` (từ `p_curr = 0.70`, giữ full-strength trong 30% thời gian cuối).
    - **Mở rộng nhóm đối thủ theo tiến độ + PFSP (`(1 - win)^1.5 + 0.08`):**
      - Từ đầu Stage 1: `aggressive`, `zone` (Hard), `commander` (trọng số `×1.5` — học dồn hoả lực & giao tranh), `bastion` (trọng số `×1.25` — đối thủ phòng ngự phản công tự viết ép phá tuyến, khác biệt với held-out `hedgehog`/`zoneeco`).
      - Từ `p_curr >= 0.20`: mở thêm `crescent` (bao vây) và `lanchester` (chọn điểm giao tranh lợi thế).
      - Từ `p_curr >= 0.25`: bật `35% VFlipPolicy` đảo đối xứng bản đồ cho đối thủ.
      - Từ `p_curr >= 0.30`: bật `self_play` với **trọng số bị chặn `×0.55`** (bài học MAT-Dec: self-play quá nặng làm sụp cuối run).
      - Luôn giữ **`12%` `Random`/`hold`** (9% Random + 3% hold) suốt toàn bộ Stage 1 để không bao giờ quên dọn bàn nhanh.
- **Dấu hiệu chạy đúng:** Log in `[hard GATE OPEN]` trong vòng ~3–6 phút đầu; sau khi mở cổng `win25` có thể nhúng nhẹ khi `noise` giảm xuống `0.12 -> 0.0` rồi phục hồi dần lên 60–90%+.

---

### Bước 8 (`Q8`): Validation song song chọn Checkpoint + Export Temperature + Transfer Hard → Easy
- **Vấn đề:**
  - Trong RL, checkpoint cuối cùng hay bị dao động hoặc sụp nhẹ so với đỉnh giữa run.
  - Validation tuần tự trên 1 env tốn 3–5 phút mỗi lần gọi, ăn mất thời gian train.
  - Chỉ chấm trên `aggr@0.1` + `zone@0.1` dễ bão hoà ở `0.92`, không biết model có đánh được `commander`/`crescent`/`lanchester`/`bastion` hay không.
- **Thay đổi cụ thể (Cell 6 `_validate_policy_parallel`, `_select_export_temperature` & Cell 7):**
  - **Validation song song 4 env** mỗi `7.5` phút trên **5 đối thủ hợp lệ**: `aggr@0.1`, `commander@0.0`, `crescent@0.0`, `lanchester@0.0`, `bastion@0.0` (4 ván/đối thủ = 20 ván chạy trên 4 env chỉ tốn ~15 giây, dùng seed riêng `41_000_000+`).
  - **Điểm chọn checkpoint cân bằng:** `score = 0.55 * mean(5 opps) + 0.45 * mean(2 worst opps)` — ưu tiên policy toàn diện, tránh chỉ thắng vài đối thủ mà thua đậm đối thủ còn lại.
  - **Chọn Export Temperature** trên cùng panel validation: thử `T ∈ {0.0, 0.05, 0.15}` (ưu tiên `T = 0.0` nếu chênh lệch ≤ `0.005` để tránh lặp deadlock).
  - **Phân bổ ngân sách 54 phút (`46` Hard → transfer `AgentQ` sang `8` Easy):** Easy kế thừa thẳng mạng Hard tốt nhất, chạy với `start_unlocked=True`, `lr: 1e-4 -> 3e-5`, `eps: 0.10 -> 0.02`.

---

## 3. Quy trình mô phỏng & chạy thực nghiệm cho thành viên nhóm

Để kết quả bảng ablation có giá trị khoa học (không bị sai lệch phần cứng như giai đoạn đầu của MAT-Dec), bạn nên chạy đúng theo **4 bước** sau:

### Bước A — Smoke test đầu-cuối (~2.5 phút)
1. Mở [A_value_based_qmix_pure.ipynb](A_value_based_qmix_pure.ipynb), đặt `SMOKE_TEST = True`.
2. Chạy toàn bộ notebook trên Kaggle (hoặc local GPU có `battle_zones`).
3. Xác nhận 4 dấu hiệu:
   - `[hard GATE OPEN]` kích hoạt thành công;
   - `[hard VAL]` và `[hard EXPORT]` chạy xong nhanh không treo;
   - `PASS TorchScript interface easy/hard (81, 21)`;
   - Sinh đủ `results_A.json` và `h7_benchmark.json`.

### Bước B — Hiệu chuẩn ngân sách Kaggle (cực kỳ quan trọng!)
> **Bài học từ MAT-Dec:** *Bước chuyển pha và chất lượng hội tụ gắn với **số env-steps / số gradient updates**, KHÔNG gắn với số phút trên các GPU khác nhau.*

1. Chạy thử 1 run ngắn (`HARD_MINUTES = 10.0`, `SMOKE_TEST = False`) trên **Kaggle T4/P100**.
2. Đọc dòng log `[hard Pure-QMIX] 10.0m step=S upd=U`:
   - Suy ra tổng ngân sách 46 phút trên Kaggle: `TARGET_STEPS ≈ 4.6 × S` (và `TARGET_UPDATES ≈ 4.6 × U`).
3. Khi chạy mô phỏng ablation trên **GPU local** (vd RTX 3050 / 3060 / 4060):
   - Thay điều kiện dừng vòng lặp `while (time.monotonic() - t0) < rl_budget:` bằng `while env_steps < TARGET_STEPS:` và đổi `progress = min(1.0, env_steps / TARGET_STEPS)`.
   - Khi đó mọi biến thể `Q0 → Q8` trên local sẽ phản ánh **đúng ngân sách tính toán của Kaggle**.

### Bước C — Kế hoạch chạy bảng Ablation (Q0 → Q8)
Chạy tối thiểu **2–3 seed** (`SEED_OFF = 0, 1000, 2000`) cho mỗi biến thể chính và ghi vào bảng:

| Biến thể | Cách tạo từ `A_value_based_qmix_pure.ipynb` | Giả thuyết cần kiểm chứng |
|---|---|---|
| `Q0_vdn_base` | Starter `value-based-baseline.ipynb` | Mốc gốc ban đầu |
| `Q1_mask` | Bật `ActionMask`, tắt shaping/curriculum (chỉ Random), 1 env | Tác dụng của `ActionMask` |
| `Q2_par_app` | + `n_envs=8` (`fork`) + `approach_coef=0.05` | Tác dụng tăng throughput + tự tìm địch |
| `Q3_duel_fast` | + `AgentQ(32ch/128h)` Dueling (so với `64ch/256h + VFlip`) | Xác nhận mạng gọn nhanh hơn thắng trong 60 phút |
| `Q4_qmix_hyb` | + `QMixer` + `iql_coef=0.5` (so với `iql_coef=1.0` thuần IQL và `0.0` thuần QMIX) | Tác dụng của Hybrid QMIX+IQL trên 81 quân |
| `Q6_reward` | + `team_mix=0.5`, `time_coef=0.005`, `etax_coef=0.012`, zone/win | Tác dụng của `combo1 + etax` (giảm độ dài ván) |
| `Q7_curr` | + `GatedMappoPFSPLeague` (so với không cổng / mở thẳng Stage 1) | Xác nhận bước chuyển pha & lịch giảm noise kiểu MAPPO |
| `Q8_full` | Bản đầy đủ (+ Parallel Val + Export Temp) | Mô hình nộp cuối cùng |

**Cột cần báo cáo trong bảng (trên seed `64_000_000`, 20 ván/đối thủ):**
- `H7` trung bình ± độ lệch (ghi đủ từng seed, vd `0.81 (0.78 / 0.84)`).
- Điểm từng đối thủ: `aggr@0.1`, `teacher`, `commander`, `crescent`, `lanchester`, `hedgehog` *(held-out)*, `zoneeco` *(held-out)*.
- Độ dài ván trung bình gặp `Random` và gặp `hedgehog`.
- `base_policy` (`EVAL_SEED`, 50 ván) chỉ ghi ở bảng **Báo cáo chính thức**, không dùng để chọn biến thể.

### Bước D — Chẩn đoán nhanh nếu kết quả chưa đạt kỳ vọng
| Triệu chứng khi xem log / H7 | Nguyên nhân khả dĩ | Tinh chỉnh ưu tiên (thử từng thứ một) |
|---|---|---|
| Stage 0 không mở cổng (chạm fallback `15%`) | `eps_stage0` quá cao hoặc `approach_coef` chưa đủ kéo quân giao tranh | Giảm `eps_stage0_start` `0.40 -> 0.30`, kiểm tra `win25` vs Random |
| `loss` tăng vọt hoặc Q nổ (> 50) | Off-policy overestimation với `n_step=5` | Giảm `n_step` `5 -> 3`, hoặc giảm `lr_start` `3e-4 -> 2e-4`, hoặc giảm `target_tau` `0.005 -> 0.002` |
| Thắng `commander` tốt nhưng `hedgehog` vẫn > 300 bước | `etax_coef = 0.012` chưa đủ mạnh hoặc tỷ lệ `bastion` thấp | Tăng `etax_coef` lên `0.018–0.022` (không quá `0.03` để tránh tự sát) và tăng trọng số `bastion` lên `1.6` |
| Mạnh ở `o0` nhưng tụt ở cuối run | Self-play hoặc `lr_end` còn dao động | Giảm `self_play` trọng số `0.55 -> 0.25` (hoặc tắt), giảm `val_every_min` xuống `5.0` |
| Điểm `T = 0.0` (argmax) thấp hơn `T = 0.05/0.15` | 81 quân argmax bị kẹt vòng lặp đối xứng | Kiểm tra log `[EXPORT] temperature scores` — cơ chế chọn `T` tự động đã xử lý việc này |

---

## 4. Những cạm bẫy ĐÃ THỬ & NÊN TRÁNH (từ kinh nghiệm MAT-Dec + QMIX)

1. **Không bật `symmetric=True` (VFlip double-forward) trong `AgentQ`:** Cắt đôi throughput trong 60 phút → đã chứng minh làm tụt điểm trên cả PR-SQL lẫn MAT-Dec. Dùng `VFlipPolicy` trên đối thủ là đủ.
2. **Không dùng mạng quá to (`64ch/256h`):** Chậm gấp ~2× trên T4, ít bước cập nhật hơn nên tổng điểm thấp hơn `32ch/128h`.
3. **Không dùng Boltzmann `Categorical(Q / 1.0)` làm behavior policy hay validation cho Q-network:** Khác với logits của PPO, chênh lệch Q-value giữa các hành động chỉ khoảng `0.1–0.5`; chia `T = 1.0` biến policy thành gần như đi ngẫu nhiên.
4. **Không thả đối thủ mạnh (`noise = 0.0`) ngay từ bước 0 ở Pure RL:** Mạng Q chưa qua bước chuyển pha bị tiêu diệt tức thì → mất hoàn toàn tín hiệu thưởng dương, rơi vào đứng im câu giờ.
5. **Không đẩy trọng số `self_play` quá cao về cuối run:** Trong MAT-Dec, self-play muộn làm entropy bật ngược và sụp điểm H7.
6. **Không kết luận từ 1 seed duy nhất:** Trên GPU, phương sai giữa các seed là rất lớn (MAT-Dec cùng code dao động 0.10–0.20 giữa các seed). Hiệu ứng nhỏ (< 0.05) cần ít nhất 3 seed để kiểm chứng.
7. **Không rò rỉ `base_policy`, `hedgehog`, `zoneeco` hay `EVAL_SEED`:** Luôn giữ đúng danh sách `TRAIN_STRONG = ("commander", "crescent", "lanchester", "bastion")` trong league và validation.
