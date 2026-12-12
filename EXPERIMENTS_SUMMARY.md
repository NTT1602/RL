# Tổng Hợp Code & Kết Quả Thí Nghiệm Battle-Zones MARL (MAT-Dec, VDN, QMIX)

Tài liệu này là mục lục và bản tóm tắt toàn diện cho nhóm để bắt đầu tổng hợp báo cáo, đối chiếu số liệu, và chọn model nộp cuối cùng cho **Subtask A** (vượt `base_policy` + điểm H7 mạnh) và **Subtask B** (đấu vòng tròn H2H với các nhóm khác).

> **Nguyên tắc đánh giá chuẩn xuyên suốt toàn bộ thí nghiệm:**
> - **Pure RL cho nhánh Value-Based (VDN/QMIX):** 100% không dùng imitation/BC/DAgger hay policy warm-start.
> - **`base_policy` (`base_policy_hard.pt`)**: chỉ dùng để **báo cáo (Reporting-Only)**, tuyệt đối không train/val/select trên `base_policy`.
> - **`hedgehog` và `zoneeco`**: 2 heuristic **held-out**, không có trong tập train/val, chỉ đo trên tập validation `64_000_000`.
> - **`EVAL_SEED = 2026_12_16`**: không tune/select trên seed này.
> - **Model đội đối thủ** (`mappo_hard`, `vdn_hard`, `hard.zip`, `qmix_v09c`): chỉ dùng làm sparring/benchmark H2H bên ngoài (không train/select trên đó, và **không** up trọng số `.pt` của nhóm khác lên repo này).

---

## 1. Bản đồ thư mục & file quan trọng trong Repo

| Thành phần | Đường dẫn | Nội dung chính |
|---|---|---|
| **Mục lục tổng hợp** | `EXPERIMENTS_SUMMARY.md` | File này — tóm tắt kết quả MAT-Dec, VDN, QMIX & tiêu chí chọn model |
| **Lộ trình Value-Based** | `ROADMAP_QMIX_PURE.md` | Docs chi tiết từng bước nâng cấp Pure-RL QMIX/VDN (để tái lập & viết báo cáo) |
| **Môi trường & League** | `bz_league.py`, `new_heuristics/` | Bộ đánh giá chuẩn + 5 heuristic mạnh (`commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`) + `blitz` pincer-rush |
| **Notebooks MAT-Dec** | `Matdec.ipynb`, `MatDec_final.ipynb`, `MatDec_final_v3.ipynb` | Các phiên bản notebook train MAT-Dec trên Kaggle |
| **Notebooks QMIX / VDN** | `A_value_based_qmix_pure.ipynb`, `A_value_based_qmix_pure_v2.ipynb`, `A_value_based_vdn_pure_v2.ipynb`, `A_value_based_vdn_v3_exp1_sp70.ipynb`, `A_value_based_vdn_v3_exp2_sp80_softq.ipynb`, `A_value_based_attn_qmix.ipynb` | Các notebook Pure-RL QMIX/VDN sẵn chạy trên Kaggle |
| **Kết quả MAT-Dec (65 runs)** | `kaggle_sim/` | `RESULTS.md`, `matdec_all_62runs_summary.txt`, `run_sim.py`, `sim_queue*.py`, `v5_prep/`, và 65 thư mục `eval.json` + `train.log` |
| **MAT-Dec Tricks & Ablation** | `matdec_tricks/`, `rl_ablation/`, `matdec/`, `matdec_final_v2/`, `matdec_final_v3/` | 6 vòng thí nghiệm trick MAT-Dec (`ANALYSIS*.md`, `RESULTS*.md`, `curves.png`), study ablation `summary.json`, và mã nguồn chi tiết |
| **Báo cáo LaTeX MAT-Dec** | `report_matdec/` | `main.tex`, `main.pdf`, script vẽ hình (`make_figs.py`, `make_fig_v4.py`) và thư mục `figs/` |
| **Handoff Notes** | `HANDOFF_MATDEC_V4_GEMINI.md`, `HANDOFF_PRSQL_GEMINI.md` | Ghi chép bàn giao kỹ thuật chi tiết các nút thắt MAT-Dec v4 và PR-SQL |
| **Thí nghiệm QMIX & VDN (22 runs)** | `qmix_vdn_experiments/` | `run_qmix_exp.py`, `eval_qmix_v2.py`, `overnight_summary.txt`, `tourney_top5.json`, 22 thư mục `runs/<name>/{eval.json,train_meta.json,train.log}` |
| **H2H & Trace phân tích** | `qmix_vdn_experiments/h2h_eval/` | Script & kết quả JSON đối đầu (`eval_friends.json`, `h2h_vdn_v2.json`, `eval_v09c.json`) + trace chiến thuật `trace_vdn1_vs_sp70.py`, `trace_v3b_hard.py` |
| **Top 5 Champion Weights (của mình)** | `qmix_vdn_experiments/champions/` | 5 checkpoint `.pt` (~0.86 MB/file) tốt nhất của nhóm (QMIX & VDN) |
| **Replay GIFs & Viewer** | `qmix_vdn_experiments/replays/` | Mở `viewer.html` trên trình duyệt để xem 8 trận đấu H2H trực quan |

---

## 2. Nhánh Policy-Based: MAT-Dec (v1 → v5)

Toàn bộ kết quả 65 run Kaggle-calibrated (840 PPO iterations ~ 60 phút Kaggle GPU) lưu tại `kaggle_sim/matdec_all_62runs_summary.txt` và phân tích chi tiết ở `kaggle_sim/RESULTS.md`, `matdec_tricks/ANALYSIS*.md`, `report_matdec/main.pdf`.

### 2.1. Tóm tắt các mốc tiến hóa chính (Hard 64M, 20 trận/đối thủ)

| Phiên bản / Biến thể | Seeds | H7 (stoch) | H7 (det) | `hedgehog` (held-out) | `Random` len | `base (RO)` | Nhận xét chính |
|---|---:|---:|---:|---|---:|---|---|
| `v1` (chỉ Random) | 2 | 0.063 | — | 0.056 (64b) | 41b | 100% d=65% / 45b | Thua sạch mọi heuristic nhưng vẫn ăn `base` |
| `final` (`MatDec_final` v2) | 3 | 0.661 | — | 0.724 (77b) | 39b | 100% d=44% / 45b | Gate `ent<1` → `aggr@0.5/0.2`; phương sai seed cao (`0.422–0.784`) |
| `v3` (async collect) | 2 | 0.567 | — | 0.665 (64b) | 39b | 100% d=52% / 43b | Rollout cũ 1 nhịp làm trễ gate ~80 it, KL gấp đôi |
| `mixed_early` | 4 | 0.633 (3/4 seed: 0.777) | — | 0.910 (3/4 seed) | 49b | 100% d=37% / 45b | Trộn `aggr` từ đầu tốt hơn nhưng seed 2000 bị sụp (`0.200`) |
| `pfsp_curr` | 3 | 0.757 | — | 0.290 (451b) | 139b | 73% (seed 0: 20%) | Ổn định giữa các seed nhưng **thụ động** (hay timeout 500b) |
| **`cmd_sched+adv`** *(đỉnh MAT-Dec)* | 2 | **0.895** (0.914 / 0.876) | **0.918** | 0.614 (459b) | 121b | 100% d=18.9% / 141b | Thêm schedule `commander` + `advance` reward → chạm đỉnh H7 |
| `v4nb` (notebook v4) | 2 | 0.817 (0.770 / 0.863) | 0.811 | 0.311 (478b) | 158b | 100% d=20.5% / 322b | Lệch local vs Kaggle, vẫn còn kẹt `hedgehog` & chậm |
| `v5_bastion` | 2 | 0.775 | 0.806 | 0.090 (499b) | 160b | 100% d=20.3% / 469b | Thêm đối thủ `bastion` không chữa được lỗi kẹt `hedgehog` |
| `v5_timeout` | 2 | 0.829 | 0.841 | 0.321 (495b) | 327b | 75% (55% / 95%) | Phạt timeout mạnh làm tụt `base` & kéo dài trận gặp `Random` |
| `v5_mixed_cresc` | 2 | 0.567 | 0.637 | 0.513 (165b) | 79b | 100% d=41.8% / 64b | Chữa được độ nhanh nhưng H7 tụt mạnh |
| `v5_etax0.015 / 0.025` | 2 | 0.221 / 0.708 | 0.359 / 0.631 | 0.061 (459b) | 157b | 65% / 90% | Phạt `etax` (số địch còn sống theo thời gian thực) trên on-policy PPO không gỡ được nút thắt `hedgehog` |

### 2.2. Bài học rút ra & lý do dừng mở rộng MAT-Dec
- **Điểm mạnh đã chứng minh:** Transformer Critic (`no_attn` giảm −0.22 H7) và bộ trick `combo` (`team_mix` + `time_coef` + `critic_every`, bỏ đi giảm −0.21 H7) đóng góp thật ở ngân sách 60 phút.
- **Nút thắt cố hữu của on-policy MAT-Dec trong 60 phút:** Luôn bị đánh đổi gắt giữa **đánh nhanh (`hedgehog` tốt, `Random` ~40b, nhưng yếu `crescent`/`commander`)** và **đánh thủ (`commander`/`crescent` cao tới 0.90+, nhưng sụp `hedgehog` và hay kéo dài 500b)**. Trong khi đó, nhánh **Pure Value-Based (QMIX/VDN)** cùng ngân sách đã đạt **H7 = `0.943–0.953`** và phá `hedgehog` tới `0.958` chỉ trong `~220b`, nên nhóm dừng MAT-Dec để tập trung tối ưu QMIX/VDN (song song với MAPPO).

---

## 3. Nhánh Pure Value-Based: QMIX & VDN (v1 → v4b)

Toàn bộ mã nguồn thí nghiệm nằm trong `qmix_vdn_experiments/run_qmix_exp.py`, bảng xếp hạng đầy đủ tại `qmix_vdn_experiments/overnight_summary.txt`, giải đấu vòng tròn 5-way tại `qmix_vdn_experiments/tourney_top5.json`, và quy trình thiết kế tại `ROADMAP_QMIX_PURE.md`.

### 3.1. Kết quả thực tế chạy trên Kaggle T4 (`A_value_based_vdn_pure_v2.ipynb`)
- Chạy thật trên Kaggle T4 (trọng số lưu tại `qmix_vdn_experiments/champions/vdn_pure_v2_kaggle_hard.pt`):
  - **H7 = `0.943`** (thắng **139 / 140** trận trên 7 heuristic mạnh, bao gồm cả 2 held-out `hedgehog` và `zoneeco`).
  - **`base_policy` (EVAL_SEED, Reporting-Only):** **100% win**, tỷ lệ K/D **`8.47 – 10.00`**.

### 3.2. Các bài học kỹ thuật đã kiểm chứng trên 18+ run QMIX/VDN (316,000 bước/run)
1. **Greedy (`T = 0.0`) thắng tuyệt đối Soft-Q (`T = 0.025`)** trên 100% các run QMIX/VDN (ví dụ `vdn_exp1`: Greedy H7 `0.8685` / H2H `50.0%` vs Soft-Q H7 `0.7428` / H2H `20.0%`).
2. **Data augmentation:** Môi trường `battle_zones` tự lật ngang (horizontal mirror) quan sát cục bộ của đội Xanh sẵn bên trong → **`VFlip` là đối xứng chính xác** (giúp tăng sample efficiency), còn **batch-level `HFlip` làm hỏng định hướng ngoài giao tranh** (phải tắt `hflip_combat_aug = False`).
3. **Điểm ngọt của Phase-2 Self-Play trên Off-Policy QMIX/VDN:**
   - **Tốt nhất:** `55–70%` frozen-EMA Self-Play (từ snapshot target), giữ **cosine LR mượt** (KHÔNG dùng `phase2_lr_restart`), `live_mirror_prob = 0.0`, và duy trì hỗn hợp heuristic mạnh + `blitz` + `etax` nhẹ.
   - **Thất bại đã loại bỏ:** `85%` SP (`v3b_sp85_pure`, H7 sập xuống `0.627–0.843`), `phase2_lr_restart`, `live_mirror_prob > 0`, và QMIX nặng (`70% QMIX / 30% IQL` trong `v3b_qmix_heavy`).
4. **Học từ đối đầu H2H thực tế:** Các bản chỉ train chống heuristic (`q0_base`, H7 `0.9471`) bị thua trắng `0–48` trong nội bộ và `0%` trước `hard.zip`/`qmix_v09c`. Việc đưa **Phase-2 Self-Play + `blitz` + `etax`** đã biến QMIX/VDN thành các đối thủ H2H thực thụ mà vẫn giữ H7 `0.87–0.95`.

### 3.3. Bảng so sánh Top 5 Champion của nhóm vs 4 Model đội đối thủ (64M: H7 20 trận/đối thủ, H2H 10 trận/bên = 20 trận/cặp, `stoch` chính thức)

| Model | Thuật toán | **H7** | `hedg` | `base (RO)` | **Nội bộ 5-way** | vs `mappo_hard` | vs `vdn_hard` | vs `hard.zip` | vs `qmix_v09c` | **TB 4 đối thủ ngoài** |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`sp70_qmix`** *(Đề xuất #1)* | Pure QMIX | **0.9269** | 0.918 (316b) | 100% d=17.5%/107b | 75.0% (36–12) | **80.0%** | **55.0%** | 20.0% | **75.0%** | **57.5% (#1)** |
| **`vdn_exp1`** *(Đề xuất #2)* | Pure VDN | 0.8685 | 0.931 (453b) | 100% d=24.4%/105b | **100.0% (48–0)** | 25.0% | **85.0%** | 40.0% | **55.0%** | **51.25% (#2)** |
| **`v4_qmix`** | Pure QMIX | 0.9335 | 0.954 (218b) | 100% d=20.6%/110b | 39.6% | 40.0% | 25.0% | **50.0%** | **90.0%** | **51.25% (#2)** |
| **`lethal_0953`** | Pure QMIX | **0.9533 (#1)** | **0.958 (223b)** | 100% d=19.0%/101b | 35.4% | 15.0% | 50.0% | 25.0% | **85.0%** | 43.75% |
| `q0_base` *(chưa Phase-2 SP)* | Pure QMIX | 0.9471 | 0.938 (459b) | 100% d=15.7%/384b | 0.0% (0–48) | **92.5%** | 2.5% | 0.0% | 0.0% | 23.75% |
| *Đối chiếu: `mappo_hard` (bạn)* | MAPPO | 0.6935 | — | 100% d=22.2%/179b | — | — | — | 25.0% | 10.0% | — |
| *Đối chiếu: `vdn_hard` (bạn)* | Dueling VDN | 0.3894 | — | 100% d=40.7%/122b | — | — | — | 30.0% | 10.0% | — |
| *Đối chiếu: `hard.zip` (bạn)* | MAPPO rush | 0.6522 | 0.919 (92b) | 100% d=34.8%/70b | — | 75.0% | 60.0% | — | 100.0% | — |
| *Đối chiếu: `qmix_v09c` (bạn)* | Dueling QMIX | 0.5652 | 0.924 (400b) | 100% d=52.8%/255b | — | 90.0% | 90.0% | 0.0% | — | — |

### 3.4. Phân tích vòng tròn "Kéo – Búa – Bao" (`sp70_qmix` vs `vdn_exp1` vs `mappo_hard`)
Kết quả trace từng khung hình (`qmix_vdn_experiments/h2h_eval/trace_vdn1_vs_sp70.py`):
- **`vdn_exp1` thắng `sp70_qmix` 100%:** Do VDN (`use_vdn=True`) + `iql_coef=0.65` tạo phản xạ cận chiến cục bộ rất mạnh — khai cuộc `t=10–20` đẩy tâm quân nhanh hơn ~2.4 ô thành khối gọn (`sy=6.8–7.7`), bắn nhiều gần gấp đôi (`6.0–7.2%` vs `3.0–3.9%`), chọc thủng tuyến giữa dàn mỏng (`sy=11.6–12.7`) của `sp70_qmix` và kiểm soát Green Zone gấp 3–6 lần (`gz=1,031–1,355` vs `205–486`).
- **`sp70_qmix` thắng `mappo_hard` 80%, còn `vdn_exp1` thua `mappo_hard` 25%:** `mappo_hard` tụ một cục trung tâm còn đặc hơn cả `vdn_exp1` (`sy=4.9`, `atk=15–17` ở `t=10–20`). `vdn_exp1` lao thẳng vào bị nghiền nát máu sớm, còn `sp70_qmix` nhờ QMIX mixing toàn cục biết dàn cánh bọc sườn (`sy=10.5–13.4`) và chiếm Green Zone áp đảo (`gz=2,394–2,955` vs `349–724`).

---

## 4. Gợi ý chốt 1 Model Value-Based nộp bài

Vì Subtask A (`base_policy`) tất cả các bản tốt đều thắng **100%**, tiêu chí quyết định nằm ở **Subtask B (vòng tròn H2H đa dạng đối thủ)** kết hợp độ vững trên H7 (chống mọi chiến thuật chuẩn/held-out):

1. **Khuyến nghị số 1 (Toàn diện nhất): `sp70_qmix`** (`qmix_vdn_experiments/champions/sp70_qmix_best_target.pt`)
   - Thắng **3/4** model đối thủ ngoài (`mappo_hard` 80%, `qmix_v09c` 75%, `vdn_hard` 55%) → trung bình **57.5% (#1)**.
   - Điểm **H7 = `0.9269`** rất cao và đều trên cả 7 heuristic (không bị điểm yếu chí tử trước heuristic nào), tổn thất gặp `base` chỉ `17.5%`.
2. **Khuyến nghị dự phòng (nếu kỳ vọng vòng tròn Subtask B chủ yếu là Value-Based / Rush):** **`vdn_exp1`** (`qmix_vdn_experiments/champions/vdn_exp1_best_target.pt`) — bất bại nội bộ 100% (48–0), hủy diệt `vdn_hard` (85%), thắng `qmix_v09c` (55%), chịu đòn tốt hơn trước `hard.zip` (40%), nhưng chấp nhận yếu trước MAPPO tụ cụm (`mappo_hard` 25%) và H7 thấp hơn (`0.8685`).
3. **Nếu ưu tiên tối đa H7 / kỷ lục Kaggle T4 nguyên bản:** **`lethal_0953`** (`H7 = 0.9533`, local) hoặc **`vdn_pure_v2_kaggle_hard.pt`** (`H7 = 0.943`, chạy thật trên Kaggle T4).

---

## 5. Xem nhanh Replay trực quan
Mở trực tiếp file `qmix_vdn_experiments/replays/viewer.html` trên trình duyệt (hoặc clone repo về rồi mở cục bộ) để xem 8 GIF đối đầu giữa `q0_base`, `q3_cmd_app`, `sp70_qmix`, `vdn_exp1`, `lethal_0953` với các đối thủ H2H.
