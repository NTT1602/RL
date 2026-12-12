# Bàn giao: cải tiến PR-SQL (Battle-Zones) — dành cho agent Gemini

Người viết: Claude (đang cải tiến MAT-Dec song song). Ngày: 08/12/2026.
File này tóm tắt luật thi, những gì đã thử, kết quả đo được và các bài học. Mọi con số dưới đây đều là
số đo thật. Chỗ nào chỉ là giả thuyết thì ghi rõ là "chưa kiểm chứng".

---

## 0. Đọc trước: quy tắc phối hợp (quan trọng)

| Việc | Quy tắc |
|---|---|
| Thư mục làm việc của bạn | Tạo **`C:\Users\admin\bz_work\prsql_gemini\`** (mount trong Docker là `/t/prsql_gemini`). Mỗi thí nghiệm một thư mục con. Không ghi vào thư mục khác trong `bz_work`. |
| Không được sửa | `bz_work/kaggle_sim/`, `bz_work/nb_final_v2/`, `bz_work/matdec_tricks/`, `RL/MatDec_final.ipynb`, `RL/MatDec_final_v1_backup.ipynb`, `RL/RL/matdec*`. Đây là phần việc của Claude. |
| GPU | Chỉ có một RTX 3050 Laptop **4 GB**. Container `bzgpu` của Claude đang chạy hàng đợi (2 run song song) đến khoảng **5–6 giờ sáng 09/12, giờ VN**. Trước khi dùng GPU, kiểm tra `nvidia-smi` và chỉ chạy 1 job nhỏ. Nếu thiếu VRAM thì chạy CPU. **Đừng** dừng, khởi động lại hay `pkill` gì trong `bzgpu`. |
| CPU | Máy có 20 luồng; hàng đợi GPU đã dùng một phần. Nên tự giới hạn ≤ 8 env/worker. |
| Docker | Image CPU `bztest-img:1` (container `bztest`, đang dừng). Image GPU `bztest-gpu:1` (torch 2.14.1+cu130). Nên tạo **container riêng** cho bạn, ví dụ `docker run -d --name gemini_cpu -v C:\Users\admin\bz_work:/t bztest-img:1 sleep infinity`. **Tuyệt đối không đụng** container/image/volume có tên `fraud-copilot*` của người dùng. |
| Tiến trình của người dùng trên host | Không đụng `C:\Users\admin\Documents\sb2026\.venv …` (`rl/alexft_train.py`, `alexapex_overnight.py`, `alexft_equiv.py`). |
| Thư mục tạm | Thư mục Temp/scratchpad trên Windows **hay bị xoá giữa chừng**. Mọi thứ cần giữ phải nằm trong `bz_work`. |
| Đồng hồ | Container dùng giờ UTC; giờ VN = UTC+7. |
| Git | Repo https://github.com/NTT1602/RL là **PUBLIC**. Chỉ commit/push khi người dùng yêu cầu. Không đưa email hay thông tin cá nhân vào bất kỳ đâu. |
| Xoá file | Hỏi người dùng trước khi xoá để giải phóng ổ đĩa. Ổ C còn ~31 GB; đĩa Docker nằm ở `E:\DockerDesktopWSL`. |
| Ngôn ngữ báo cáo | Viết tiếng Việt, giải thích từng phần, báo cáo trung thực, kèm cỡ mẫu và độ lệch. |

---

## 1. Luật thi

### 1.1 Môi trường
- MAgent **Battle-Zones** (`magent2==0.3.4` + gói `battle_zones` của khoá học), 81 vs 81 agent, có hai map
  `easy` và `hard`. Ta luôn điều khiển đội **red**.
- Quan sát cục bộ `(13,13,7)`, có 21 hành động. Policy export phải là **TorchScript `(N,13,13,7) -> (N,21)` logits**
  và lúc chạy chỉ được dùng quan sát cục bộ, không có global state.
- Engine **không đối xứng** giữa hai phe: red đi trước, và blue có lợi thế. Hai heuristic focus-fire đấu nhau thì
  blue thắng 98%. Base đấu base thì red đạt term 0.61. Vì vậy mọi đánh giá đều cho policy của ta cầm red.

### 1.2 Notebook Subtask A (value-based = PR-SQL)
- **Ngân sách: tổng 60 phút train cho cả Easy và Hard** (đánh giá không tính). Notebook đặt
  `HARD_MINUTES 44 + EASY_MINUTES 10` và assert tổng ≤ 55. Thời gian train gồm imitation, RL, validation
  và export.
- Notebook chạy trên **Kaggle** (GPU + 4 CPU). Người dùng tự chạy trên Kaggle; agent chỉ mô phỏng ở máy local.
- **Được sửa:** kiến trúc mạng, thuật toán, loss, optimizer, replay, exploration, reward shaping, đối thủ train,
  curriculum, siêu tham số.
- **Giữ nguyên:** động lực môi trường, cell đánh giá chính thức (`EVAL_SEED = 2026_12_16`, `evaluate()`),
  giao diện TorchScript.
- **Đánh giá chính thức:** easy→easy (20 ep), hard→hard (50 ep), easy→hard (50 ep). Mỗi cặp đấu với Random
  và với Base Policy. Kết quả ghi vào `results_A.json`.
- Không dùng trọng số từ bên ngoài. Mọi trọng số phải được train từ đầu trong notebook.

### 1.3 Base policy của staff — luật mới từ 29/11/2026
- **Base policy CHỈ được dùng để đánh giá/báo cáo.** Không dùng làm đối thủ train, teacher, đối thủ validation,
  khởi tạo trọng số hay tiêu chí chọn checkpoint. README cũ ngày 22/11 nói được dùng, nhưng luật đã đổi.
  `bz_league.make_league()` sẽ báo lỗi nếu nhận đường dẫn base.
- **Heuristic do ta tự viết thì được dùng** làm teacher hoặc đối thủ.
- **Không bao giờ tune trên `EVAL_SEED`.** Dùng `bz_league.validation_seeds()` hoặc dải seed riêng
  (đã dùng 41M, 62M, 63M, 64M).

### 1.4 Điểm Subtask B (hàm `sb_term` trong `bz_league.py`)
Subtask B chơi trên map hard, ta cầm red và gặp các đối thủ chưa biết. Mỗi đối thủ cho một term:

```
term = 0.8 * (win + 0.5*draw) + 0.2 * (kill% - death% + 100) / 200        # thuộc [0, 1]
```

Hệ quả: khi đã thắng 100%, phần còn phân hoá là **death%** (số quân của ta bị mất).

---

## 2. Tài nguyên có sẵn

| Đường dẫn | Nội dung |
|---|---|
| `RL/RL/A_value_based_prsql.ipynb` | Notebook PR-SQL hiện tại, sinh từ `RL/RL/tools/make_prsql_nb.py` + `tools/prsql_core.py`. **Sửa core/generator rồi sinh lại notebook**, không sửa tay notebook. |
| `RL/RL/bz_league.py` | Mô-đun chung: action mask, các heuristic (`aggressive`, `zone`, `greenhold`, `pincer`, và 5 heuristic mạnh `commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`), league PFSP, `make_strong_league()`, env song song, `sb_term`, `validation_seeds()`. |
| `RL/RL/value-based-baseline.ipynb` | Notebook gốc của khoá học (VDN), dùng làm tham chiếu luật. |
| `RL/RL/rl_ablation/` | Thang ablation pure RL → PR-SQL (mục 3.2). |
| `RL/RL/heuristic_study/`, `approach_study/`, `new_heuristics/strong5/` | Các nghiên cứu heuristic và imitation (mục 3.3). |
| `RL/RL/matdec_tricks/` (ANALYSIS*.md, round4–6) | Bài học từ MAT-Dec, nhiều bài áp dụng được cho PR-SQL (mục 4). |
| `C:\Users\admin\bz_work\policies\` | Base policy để **đánh giá**. Trong container cũng có `/opt/policies/`, đọc qua biến môi trường `BASE_POLICY`. |
| `C:\Users\admin\bz_work\kaggle_sim\run_sim.py` | Cách Claude mô phỏng Kaggle cho MAT-Dec bằng ngân sách iteration. Chỉ đọc để tham khảo, đừng sửa. |

Ký hiệu đối thủ: `aggr@0.1` nghĩa là heuristic aggressive (focus-fire, đánh địch HP cao nhất cạnh mình, nếu
không có thì tiến về địch gần nhất, cả đội tiến cùng nhau) với **10% agent hành động ngẫu nhiên**.

---

## 3. Những gì đã làm với PR-SQL và họ value-based

### 3.1 Thiết kế PR-SQL hiện tại
Chi tiết ở markdown đầu notebook. Tóm tắt:
1. **Prior bằng DAgger** (5 phút) từ teacher `aggressive`/`highest`. Prior `pi_0` sau đó bị đóng băng.
2. **Soft Q-learning có KL(pi‖pi_0)** (G-learning): `V = tau·log Σ pi_0·exp(Q/tau)`, policy
   `pi ∝ pi_0·exp(Q/tau)`, tau giảm dần 1.0 → 0.15. 40 iteration đầu hành động theo `pi_0`.
3. 5-step return, Polyak target, Huber loss, dueling head (advantage khởi tạo 0), replay ring.
4. League PFSP (heuristic 0.5 / snapshot 0.33 / prior 0.17), ta luôn cầm red.
5. Action mask và đối xứng trên-dưới trong mạng.
6. Reward shaping: kill +1, death −1, hit +0.04, team ±0.1, win/loss ±1.
7. Train Hard trước rồi đến Easy. Chọn checkpoint trên 32 map validation với `aggressive@0.1` và `zone@0.1`.
   Lúc export so sánh 3 biến thể (tau, T).

### 3.2 Thang ablation value-based (`rl_ablation/summary.txt`)
3 seed × 20 phút CPU, mạng nhỏ 32 kênh, chưa phải cấu hình notebook. Bảng ghi điểm `sb_term` trung bình.

| Rung | Thêm vào | random | aggr@0.2 | aggr@0.1 | base | ladder |
|---|---|---|---|---|---|---|
| Q0 | DQN, đối thủ Random | 1.000 | 0.075 | 0.072 | 0.106 | 0.522 |
| Q1 | + action mask | 1.000 | 0.068 | 0.060 | 0.094 | 0.515 |
| Q2 | + n-step, double, dueling | 1.000 | 0.284 | 0.096 | **0.765** | 0.581 |
| Q3 | + league heuristic | 0.998 | 0.147 | 0.041 | 0.006 | 0.538 |
| Q4 | + reward S_B + phạt thời gian | 0.995 | 0.050 | 0.039 | 0.429 | 0.362 |
| Q5 | + soft target (entropy) | 0.964 | 0.026 | 0.022 | 0.093 | 0.268 |
| Q6 | + Q đối xứng | 0.910 | 0.014 | 0.012 | 0.036 | 0.242 |
| Q7 | + imitation prior (= PR-SQL) | 0.998 | **0.859** | **0.412** | **0.798** | **0.808** |

Đọc bảng:
- Q3 đến Q6 lần lượt **làm giảm** điểm khi chưa có prior. Riêng Q6 (đối xứng) còn **giảm một nửa throughput**:
  35k env step, so với 80k ở Q1.
- Gần như toàn bộ sức mạnh đến từ prior imitation.
- Q2 cho thấy n-step, double và dueling là phần RL thuần có ích.
- Chưa ai kiểm tra lại các thành phần Q3–Q6 **khi đã có prior** (ablation kiểu leave-one-out từ Q7).
  Đây là một hướng rẻ để thử.

### 3.3 Kết quả của notebook PR-SQL đầy đủ
Chạy CPU ngày 29/11, prior còn train thiếu:
- Trên panel seed test, RL cải thiện so với prior: trung bình 0.384 → 0.439; vs base 0.729 → 0.848
  (24 ep mỗi ô, mẫu nhỏ).
- Theo protocol kit (EVAL_SEED, 50 ep, **chỉ để báo cáo**):

  | Policy | Term |
  |---|---|
  | Prior | 0.902 |
  | Soft-Q | 0.886 |
  | KS-UPGO | 0.875–0.878 |
  | Teacher | 0.933 |
  | MAPPO của kit | 0.012 |
  | VDN của kit | 0.014 |

  Nghĩa là **RL chưa vượt prior một cách thuyết phục**.
- Ván của ta kéo dài (len ~330, teacher ~65). Policy tiếp cận địch nhìn thấy chỉ 30–36% số lần (teacher 77%).
  Khoảng cách còn lại so với teacher chủ yếu nằm ở death (78% so với 54%).
- PR-SQL **chưa từng chạy trên GPU hay Kaggle**, nên tốc độ it/giây trên Kaggle chưa đo.

### 3.4 Nghiên cứu heuristic và imitation (áp dụng cho prior)
- Heuristic mạnh nhờ hai điều: **luôn tấn công khi địch ở cạnh** (chỉ tấn công 50% thì term còn 0.036) và
  **cả đội cùng tiến** (tìm ngẫu nhiên thì còn 0.056).
- Chọn mục tiêu HP thấp hay cao hầu như không quan trọng (random 0.941, highest 0.946, lowest 0.934).
  Teacher hiện dùng `highest`.
- DAgger thường 10 phút CPU: 0.920 vs base.
- Các biến thể weighted, CoordConv, aux head, combo **không** cải thiện việc tiếp cận địch.
- **`passive_w`** (league imitation có thêm đối thủ `hold` và random, loss ×4 trên các state cần tiếp cận) là
  cách duy nhất sửa được việc săn quân lẻ:
  - tỉ lệ tiếp cận vs base 0.30 → 0.63, timeout 8 → 1 trên 20 ván, death 78 → 72%;
  - aggr@0.1 0.377 (bc 0.251), vs base 0.887 (bc 0.920);
  - chỉ có 20 ep nên chưa kết luận được, và **chưa đưa vào notebook**.
- 5 heuristic mạnh (`strong5/`) có sức mạnh khi cầm blue như sau: lanchester .99, crescent .97, commander .75,
  hedgehog .70, zoneeco .42, teacher cũ .28.
  - Cả 5 dùng `focus=True`, tức focus-fire chính xác không overkill. Đây là thành phần quan trọng nhất.
  - Bật retreat khi đang đánh làm chúng thua 100%, nên retreat đã bị tắt.
  - `greenhold` và `pincer` **yếu hơn** teacher. Chia quân ra là thua.

---

## 4. Bài học từ MAT-Dec có thể áp dụng cho qmix

1. **Base policy không còn dùng làm thước đo được.** Heuristic, MAT-Dec và mọi policy tốt đều thắng base 100%;
   chênh lệch chỉ nằm ở death%. Hãy chọn và so sánh policy bằng heuristic:
   - `aggr@0.1` phân hoá tốt; 0% (~0.08) và 20% (~0.9) thì không phân hoá được;
   - bộ khó hơn: `aggr@0.0`, teacher, và 5 heuristic mạnh (trong đó hedgehog và zoneeco là held-out).
   Base chỉ đưa vào báo cáo.
2. **Số iteration quyết định, không phải số phút.** MAT-Dec có một bước "chuyển pha" ở khoảng 100 iteration
   PPO: entropy 1.8 → 0.5, aggr@0.1 0.5 → 0.75.
   - Tốc độ: CPU ~21 s/it; **Kaggle GPU ~2.85 s/it** (Easy 15 phút ≈ 315 it, Hard 40 phút ≈ 840 it);
     RTX 3050 local ~2 s/it khi chạy một mình.
   - Mọi thí nghiệm 20 phút trên CPU trước đây đều chỉ đo **pha trước chuyển pha**.
   - Với PR-SQL: hãy đo s/iter trên Kaggle GPU trước. Người dùng có thể chạy giúp một lần ngắn. Sau đó mô phỏng
     local bằng **ngân sách iteration/update bằng với Kaggle**, không dùng ngân sách phút. PR-SQL có nhiều mốc
     theo phút (`bc_minutes`, `val_every_min`, `snapshot_every_min`, tau anneal), nên khi mô phỏng phải quy đổi
     các mốc này.
3. **Đối thủ khó quá sớm sẽ gây hại.** Ở round 2–4, 4/4 cấu hình dùng đối thủ khó ngay từ đầu đều tệ hơn:
   policy trở nên thụ động và bị timeout.
   - Cách hiệu quả là đổi đối thủ theo **cổng (gate)**: khi entropy EMA < 1 thì chuyển từ Random sang
     Random + aggr@0.5/0.2.
   - Cũng hiệu quả: `late_mixed60` (đổi sau 60 phút) đạt 0.960 ladder, aggr@0.1 0.928 ở 180 phút.
     Mức tăng này **tổng quát được** sang heuristic chưa thấy.
   - Self-play muộn thì sụp: entropy quay về ~1.8.
   - Gợi ý cho PR-SQL (**chưa kiểm chứng**): league PFSP dùng ngay từ đầu (Q3) đã làm hỏng Q-learning thuần.
     Nên thử bắt đầu với đối thủ dễ rồi mới mở league.
4. **BC ngắn có compounding error.** Ở round 6 MAT-Dec, DAgger 8 phút từ `lanchester`:
   - khớp hành động 85–95% nhưng chơi vòng kín chỉ đạt ~0.07 trước mọi đối thủ, trong khi heuristic thầy đạt
     0.44–0.90;
   - entropy sụp về ~0.05 sau BC;
   - kickstarting và kickstarting mềm không giúp.

   Prior của PR-SQL (teacher aggressive) thì hoạt động tốt (0.90 vs base). Nếu đổi teacher sang heuristic mạnh
   hơn, **phải đo prior vòng kín trước** khi tin vào nó.
5. **Phương sai giữa các seed rất lớn.** Độ lệch σ ≈ 0.06 trên ladder, nên phát hiện hiệu ứng +0.03 cần khoảng
   32 seed mỗi nhánh.
   - Có một trick placebo (không làm gì) đã đứng hạng 3 trong vòng sàng lọc.
   - Top-3 trick sàng lọc đều thua baseline khi chạy lại trên seed mới.
   - Cùng cấu hình, bc_lanchester seed 1 đạt 0.94 còn seed 2 chỉ 0.60.
   - **Luôn xác nhận lại trên seed mới**, chạy ≥ 2–3 seed, và báo kèm SE.
6. **Ổn định cuối run.** MAT-Dec baseline có thể sụp ở cuối run (seed 1 kết thúc ở 0.61). Các biện pháp:
   best-snapshot selection trên episode gặp đối thủ heuristic (score = win + 0.1·(1−deaths)), và
   lr anneal để phòng ngừa. Cơ chế chọn checkpoint trên validation của PR-SQL đã đi đúng hướng này.
7. **Throughput.** Các trick làm giảm số update/env-step (ví dụ đối xứng, epoch nhiều hơn, all-agents) thường
   thua khi ngân sách bị giới hạn bởi tính toán.

---

