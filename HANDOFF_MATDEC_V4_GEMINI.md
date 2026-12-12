# Bàn giao: MAT-Dec (Subtask A, policy-based) — trạng thái đến hết bản v4 — dành cho agent Gemini

Người viết: Claude. Ngày: 10/12/2026.

File này tóm tắt luật, hạ tầng, các thí nghiệm đã chạy, kết quả đo và các câu hỏi còn mở. Người dùng sẽ giao
việc cụ thể sau.
- Mọi con số dưới đây đều là số đo thật.
- Chỗ nào chỉ là giả thuyết thì ghi rõ "chưa kiểm chứng".

Luật thi chi tiết (môi trường, notebook, điểm `sb_term`) đã có trong `HANDOFF_PRSQL_GEMINI.md` mục 1, file này
không chép lại.

---

## 0. Quy tắc bắt buộc (đọc trước)

| Việc | Quy tắc |
|---|---|
| **Base policy của staff** | **Chỉ dùng để đánh giá/báo cáo.** Không dùng làm đối thủ train, teacher, đối thủ validation, khởi tạo, hay tiêu chí chọn checkpoint/biến thể. Quyết định giữ hay bỏ một biến thể **chỉ dựa trên heuristic**: H7 (mục 2) và độ dài ván gặp hedgehog/Random < 150 bước. |
| Seed | Không bao giờ tune trên `EVAL_SEED` (2026_12_16). Dùng `bz_league.validation_seeds(20, base=64_000_000)` (chuẩn) hoặc dải 65M–67M. |
| Heuristic của nhóm | Được dùng làm teacher/đối thủ: `aggressive`, `commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`. **Hedgehog và zoneeco đang là held-out**, chưa từng dùng để train. Nếu train với chúng thì phải báo rõ, và H7 không còn là held-out nữa. |
| Kaggle | Người dùng tự chạy trên Kaggle. Agent chỉ mô phỏng trên GPU local **theo số vòng**, không theo số phút (mục 1.2). |
| Thư mục | Mỗi thí nghiệm một thư mục riêng, gọn gàng. Không sửa hay xoá kết quả cũ trong `bz_work/kaggle_sim/`; muốn thêm biến thể thì thêm vào, không đổi biến thể cũ. |
| Docker | Container GPU `bzgpu` (image `bztest-gpu:1`), mount `C:\Users\admin\bz_work` → `/t`. **Tuyệt đối không đụng** container/image/volume `fraud-copilot*` của người dùng. |
| Tiến trình của người dùng trên host | Không đụng `C:\Users\admin\Documents\sb2026\.venv …` (`rl/alexft_train.py`, `alexapex_overnight.py`, `alexft_equiv.py`). |
| GPU | Một RTX 3050 Laptop 4 GB, chạy tối đa **2 run song song**. Số run song song đặt trong `kaggle_sim/conc.txt`. |
| Đồng hồ | Container dùng giờ UTC; giờ VN = UTC+7. |
| Git | Repo https://github.com/NTT1602/RL là **PUBLIC**. Chỉ commit/push khi người dùng yêu cầu. Không đưa email hay thông tin cá nhân vào bất kỳ đâu. |
| Xoá file | Hỏi người dùng trước khi xoá để giải phóng ổ đĩa. |
| Khi xong việc | Tắt keep-awake: xoá `bz_work/KEEP_AWAKE` và dừng `keep_awake.ps1`. Sau đó `docker stop bzgpu`, tắt Docker Desktop, `wsl --shutdown`. |
| Báo cáo | Viết tiếng Việt, giải thích từng phần, trung thực, ghi rõ số run và khoảng dao động. |

### Trạng thái hàng đợi (cập nhật 12:35 UTC ngày 10/12)
- `sim_queue12` đã xong cả 4 run (12:30 UTC). Kết quả ở mục 4.
- **Lưu ý về `sim_queue13`:** bản đầu tiên kiểm tra chuỗi `"QUEUE12 DONE"` trong `sim_queue.log`, nhưng chính nó lại ghi dòng `"queue13: waiting for QUEUE12 DONE..."` vào cùng file đó. Vì vậy nó tưởng queue12 đã xong và khởi chạy sớm lúc 12:10. Trong khoảng 20 phút cuối, GPU chạy 4 run cùng lúc.
  - Không ảnh hưởng kết quả, vì mô phỏng tính theo số vòng. Mỗi run chỉ chậm đi (6–7 s/vòng).
  - Khi viết hàng đợi chờ hàng đợi khác, đừng kiểm tra một chuỗi mà chính mình cũng ghi vào log. Nên chờ file `DONE` hoặc `eval.json` của từng run.

---

## 1. Hạ tầng

### 1.1 File quan trọng
| Đường dẫn | Nội dung |
|---|---|
| `bz_work/nb_final_v2/MatDec_final.ipynb` | Notebook v2. Easy của v4 giống hệt bản này. Có `build.py` và các `cell_*.py`. |
| `bz_work/nb_final_v4/build_v4.py` | Sinh `MatDec_final_v4.ipynb` từ notebook v2. Mỗi thay đổi là một `rep()` và phải khớp đúng một lần. **Sửa build rồi sinh lại notebook, đừng sửa tay notebook.** Script cũng sinh `smoke.py` (code của notebook dạng .py). |
| `bz_work/nb_final_v4/heur_src.py` | Dòng 47–617 của `work/bz_league.py` (các heuristic), được nhúng vào notebook dưới dạng module `bz_heur`. |
| `bz_work/nb_final_v4/smoke_run.sh` | Smoke test: `SMOKE_TEST=True`, Hard 3 phút, đếm số lần phạt adv kích hoạt. |
| `bz_work/kaggle_sim/run_sim.py` | Mô phỏng Kaggle: nhận code notebook dạng .py, thay vòng lặp theo thời gian bằng `while it < ITER_BUDGET` (Easy 315, Hard 840). Biến thể và mod chọn qua `VARIANT="base+mod1+mod2"`, seed qua `SEED_OFF`. `SKIP_EASY=1` bỏ train Easy. |
| `bz_work/kaggle_sim/eval_run.py` | Chấm một run trên seed 64M, 20 ván mỗi đối thủ, ghi `<run>/eval.json`. Key `hard|X` là chơi lấy mẫu, `hard0|X` là argmax. Mỗi dòng có `term`, `win`, `death`, `length`. |
| `bz_work/kaggle_sim/agg_sim.py` | Gom tất cả `eval.json` thành bảng. |
| `bz_work/kaggle_sim/sim_queue12.py` | Mẫu hàng đợi: danh sách JOBS gồm (tên, VARIANT, SEED_OFF, notebook); chạy song song theo `conc.txt`; chấm ngay sau khi train xong. |
| `bz_work/v16_lessons/RESULTS.md` | Nhật ký kết quả chi tiết của từng bước (bước 0 đến bước 5). |
| `bz_work/v16_lessons/step4_engage/` | Công cụ chẩn đoán giằng co: `diag_standoff.py`; `check_still2.py` đo đứng yên theo vị trí. |
| `bz_work/work/bz_league.py` | Mô-đun chung: heuristic, `run_matchups`, `episode_terms`, `validation_seeds`. Bản trong repo là `RL/RL/bz_league.py`. |
| `bz_work/duel_ndm/` | Việc còn dở: đấu MAT-Dec với model MAPPO của nhóm khác. `duel.log` cho thấy lần chạy trước **chưa ra `duel.json`**, cần chạy lại. |

### 1.2 Cách chạy một mô phỏng
Kaggle GPU chạy khoảng 2.85–3 s/vòng, nên Easy 15 phút ≈ 315 vòng và Hard 40 phút ≈ 840 vòng. Local RTX 3050 chạy 2 run song song thì mất khoảng 90 phút mỗi cặp run Hard.
```
# trong container bzgpu, thư mục /t/kaggle_sim
VARIANT=cmd_sched+adv SEED_OFF=0 SKIP_EASY=1 python -u run_sim.py /t/nb_final_v2/smoke.py /t/kaggle_sim/<tên run> > <tên run>.log 2>&1
python -u eval_run.py <tên run>
# hoặc viết sim_queueN.py theo mẫu sim_queue12.py rồi:
docker exec -d bzgpu bash -c "cd /t/kaggle_sim && python -u sim_queueN.py > sim_queueN.out 2>&1"
```
- Biến thể `cmd_sched`, `adv`, `adv2`, ... là các khối `rep()` trong `run_sim.py` áp lên notebook v2.
- Notebook v4 thật thì chạy bằng `VARIANT=final` với `/t/nb_final_v4/smoke.py`. `run_sim` tự đổi `sampler.prog` từ thời gian sang số vòng.

Các lỗi đã gặp khi làm việc:
- Heredoc trong bash nuốt dấu `\`. Nên ghi khối code ra file rồi ghép bằng python.
- `pkill -f` khớp luôn chính lệnh của mình. Nên kill theo PID.
- `get_pos` trả mảng co lại khi có quân chết. Phải map theo `get_agent_id`.

---

## 2. Thước đo

- **Điểm một ván** (`sb_term`): `0.8·(win + 0.5·draw) + 0.2·(kill% − death% + 100)/200`.
- **H7** = trung bình điểm trên 7 heuristic: `aggr@0.1`, `teacher`, `commander`, `crescent`, `lanchester`, `hedgehog`, `zoneeco`. Map Hard, ta cầm red, 20 ván mỗi đối thủ, seed 64M.
- **Luật giữ/bỏ:**
  - H7 cao hơn;
  - ván gặp **Random < 150 bước**;
  - ván gặp **hedgehog < 150 bước** (chưa biến thể nào đạt).
- **Nhiễu giữa các run rất lớn.** GPU không tất định, nên cùng seed chạy lại vẫn ra kết quả khác:
  - v2 gộp 5 run: H7 = 0.649, dao động 0.42–0.78;
  - `final+snaps` chỉ thêm lưu snapshot mà o0 tụt từ 0.784 xuống 0.556.
  
  **Cần ≥ 3–4 run mỗi biến thể mới kết luận được chênh lệch < 0.1.** Phần lớn bảng dưới đây chỉ có 2 run.

---

## 3. Các phiên bản notebook

| Bản | Easy | Hard |
|---|---|---|
| v2 (`nb_final_v2`) | MAT-Dec v2 | MAT-Dec v2 |
| **v4** (`nb_final_v4`, người dùng đã chạy trên Kaggle) | giống v2 | v2 với 3 thay đổi: lịch đối thủ commander, phạt `adv`, export argmax |

**MAT-Dec v2 gồm:**
- actor CNN 32/128 có ActionMask;
- critic Transformer trên token của từng agent;
- combo1: `team_mix 0.5`, `time_coef 0.005`, `critic_every 4`;
- đối thủ: Random cho đến khi entropy EMA < 1 (cổng), sau đó thêm aggressive;
- chọn snapshot.

**Ba thay đổi Hard của v4:**
1. **Lịch commander** (`cmd_sched`), tính theo tiến độ p = thời gian đã chạy / ngân sách:
   - p < 0.06: 40% Random, 60% commander với nhiễu 0.5;
   - sau đó: 15% Random, 85% commander, nhiễu giảm 0.35 → 0.10 (tới p = 0.45) → 0 (tới p = 0.80);
   - không có cổng, export bản cuối.
2. **Phạt `adv`:**
   - Điều kiện địch đứng thủ: ≥ 80% quân địch xê dịch ròng ≤ 1 ô (Chebyshev) trong 6 bước.
   - Khi đó, quân mình nào không tiến gần địch gần nhất hơn so với 6 bước trước, và không ra đòn trong 6 bước đó, bị trừ 0.1 mỗi bước. Phạt tính riêng cho từng quân, sau `team_mix`.
   - Vị trí lấy từ engine qua `env.env.get_agent_id/get_pos`, chỉ dùng để tính reward, không đưa vào quan sát.
3. **Export argmax:** bọc model bằng `_Sharpen`, nhân logits với 1e4.

---

## 4. Kết quả (Hard, H7 trên seed 64M; base chỉ báo cáo)

### 4.1 Các biến thể chính (bản cuối; "/" ngăn cách seed o0 và o1000)
| Biến thể | H7 lấy mẫu | H7 argmax | Thắng hedgehog | Ván gặp hedgehog | Ván gặp Random | Base (chỉ báo cáo) |
|---|---|---|---|---|---|---|
| v2 (5 run) | 0.649 (0.42–0.78) | +0.022 TB | — | < 90 | < 90 | thắng 100% |
| cmd_sched | 0.859 / 0.823 | 0.863 / 0.833 | 0.80 / 0.15 | 500 / 466 | 139 / 163 | 1.00, 498 bước / 0.90, 500 bước |
| cmd_sched+ap | 0.791 / 0.810 | — | 0.10 / 0.05 | khoảng 490 | — | — |
| cmd_sched+eng (c=0.01) | 0.736 / 0.908 | 0.694 / 0.923 | 0.00 / 0.70 | 412 / 416 | 148 / 106 | — |
| cmd_sched+eng0.03 | 0.803 / 0.742 | 0.871 / 0.744 | 0.05 / 0.00 | 500 / 377 | 93 / 153 | — |
| cmd_sched+still | 0.932 / 0.842 | 0.903 / 0.894 | 0.85 / 0.20 | 344 / 408 | 117 / 159 | 0.80 / 0.65, 500 bước |
| **cmd_sched+adv** | **0.914 / 0.876** | **0.935 / 0.901** | 0.75 / 0.50 | 488 / 429 | 109 / 133 | 1.00, 114 bước / 1.00, 167 bước |
| **v4 notebook mô phỏng** | **0.770 / 0.863** | **0.765 / 0.857** | 0.00 / 0.60 | 455 / 500 | 151 / 164 | 1.00, 238 bước / 1.00, 406 bước |
| cmd_sched+adv2 | 0.840 / 0.795 | 0.829 / 0.789 | 0.40 / 0.45 | 498 / 500 | 166 / 153 | 1.00, 378 bước / 1.00, 442 bước |

Chú thích các mod:
- `ap`: phần thưởng chống thụ động kiểu cũ.
- `eng`: phạt mỗi quân, mỗi bước, khi đang giằng co (thấy địch nhưng ≥ 8 bước không bên nào đánh).
- `still`: phạt quân xê dịch ≤ 1 ô và không đánh khi địch đứng thủ.
- `adv2`: như `adv`, thêm điều kiện: quân đã đứng cách địch ≤ 2 ô mà 6 bước không đánh cũng bị phạt.

Đọc bảng:
- **Lịch commander là thay đổi lớn nhất** (H7 0.65 → khoảng 0.84). Nhưng nó dạy model **đứng chờ**: ván với hedgehog kéo tới 500 bước.
- `adv` và `still` cho H7 cao nhất (TB 0.895–0.918) và làm ván gặp commander/crescent/lanchester ngắn lại (80–120 bước, trước đó 150–290). **Ván gặp hedgehog vẫn 344–500 bước ở mọi biến thể.**
- `ap`, `eng`, `eng0.03`: không đạt.
- **`adv2` kém hơn `adv`, nên bỏ.** H7 TB 0.818 (argmax 0.809), so với `adv` 0.895 (argmax 0.918). Cả 2 run đều có ván gặp Random > 150 bước, và ván gặp hedgehog kéo tới 500 bước. Riêng o1000, điểm gặp crescent tụt còn 0.55.
- **Notebook v4 thật đạt 0.770 / 0.863 (TB 0.817; argmax 0.811)**, thấp hơn cả 2 run `adv` của `run_sim`. Cả 2 run v4 đều có ván gặp Random > 150 bước (151 / 164).
  - Mình đã so code: lịch đối thủ (nhiễu, tỉ lệ Random, seed của commander), cách tắt cổng, đoạn `adv` trong worker và chỗ cộng phạt vào reward (sau `team_mix`, phạt cá nhân) đều **giống hệt** `cmd_sched+adv` trong `run_sim`. Khác biệt duy nhất là notebook chỉ áp phạt cho Hard; không ảnh hưởng vì các run mô phỏng đều đặt `SKIP_EASY=1`.
  - Vì vậy chênh lệch nhiều khả năng là **nhiễu giữa các run**: v2 cùng code mà dao động 0.42–0.78.
  - **Ước lượng trung thực cho họ `cmd_sched+adv` là gộp 4 run: H7 0.856 (argmax 0.865).** Con số này chỉ nhỉnh hơn `cmd_sched` trơn (0.841, argmax 0.848) khoảng +0.015, nằm trong vùng nhiễu. Nói cách khác, **lợi ích của `adv` chưa được chứng minh**; con số 0.895/0.918 trong phần tóm tắt v4 là của 2 run may mắn.
  - Run Kaggle thật (mục 4.2) giằng co với base, khớp với hai run v4nb: ván gặp base kéo dài 238 / 406 bước.

### 4.2 Run Kaggle thật của notebook v4 (người dùng chạy, 60 phút, EVAL_SEED, chỉ để báo cáo)
- Hard: 743 vòng, khoảng 3 s/vòng. Train win40 đạt 0.97–1.00 từ vòng khoảng 420; entropy cuối 0.7; EV khoảng 0.5.
- Cú tụt win ở vòng 320–400 (xuống khoảng 0.15) **là bình thường**. Lúc đó nhiễu của commander giảm nên đối thủ mạnh lên. Mọi run mô phỏng `cmd_sched*` đều có cú tụt này ở vòng 235–435, rồi hồi lại.

| Cặp | Thắng | Hoà | Thua | Kill | Death | Độ dài |
|---|---|---|---|---|---|---|
| easy→easy random | 100% | | | 100% | 0% | 37 |
| easy→easy base | 100% | | | 100% | 56.6% | 39 |
| hard→hard random | 100% | | | 100% | 0% | 116 |
| **hard→hard base** | **64%** | **10%** | **26%** | **8.5%** | **6.6%** | **500** |
| easy→hard random | 100% | | | 100% | 0% | 58 |
| easy→hard base | 94% | | 6% | 98.1% | 65.7% | 134 |

**Kết luận:** model không phải chưa hội tụ. Với đối thủ train (commander) nó đã bão hoà. Hard→hard gặp base là **giằng co tới hết giờ**: hai bên chỉ mất 7–8% quân, giống hệt lỗi gặp hedgehog. Base và hedgehog đều là kiểu **đứng thủ và có phản đòn**.

---

## 5. Bài học và chẩn đoán

1. **Phải đo "đứng yên" theo vị trí, không theo hành động.**
   - Hedgehog chọn STAY 37% số bước, nhưng xê dịch ròng ≤ 1 ô ở 79% quân.
   - `cmd_sched` thì đi lòng vòng: chỉ 17% quân đứng yên theo vị trí.
   - v2 có 28% quân đứng yên, nhưng là đứng tại chỗ để đánh.
2. **Chẩn đoán giằng co** (`step4_engage/diag.log`, 10 ván gặp hedgehog):
   - `cmd_sched` thấy địch 94–100% số bước, giằng co 20–53% số bước, đứng cách địch khoảng 3.2 ô, đúng khoảng cách hedgehog giữ.
   - v2 thì giằng co 0%, khoảng cách khoảng 2 ô, xông vào và thắng 0.9–1.0.
3. **Vì sao phạt (`adv`/`still`/`eng`) không phá được thế đứng thủ:**
   - Phạt chỉ bật khi địch đứng thủ, mà lúc train commander gần như không bao giờ đứng thủ. Phạt chủ yếu bật khi gặp Random (đi lung tung tại chỗ), mà Random không phản đòn. Model chưa từng luyện cách tiến vào một đội **đứng thủ và có phản đòn**.
   - Tiến vào đội đang thủ thì mất quân (−1 mỗi quân), còn đứng chờ chỉ mất 0.1 mỗi bước.
   
   (Giải thích này chưa kiểm chứng bằng thí nghiệm riêng.)
4. **Argmax** tốt hơn lấy mẫu ở 10/11 cặp đo với v2. Với họ `cmd_sched` thì gần như không đổi, có run còn kém hơn (−0.075). Hiệu ứng nhỏ.
5. **Chọn checkpoint** (bước S, 8 run):
   - Chọn snapshot bằng bộ commander/crescent/lanchester (seed 66M, argmax) tốt hơn lấy bản cuối trung bình +0.042.
   - So với luật chọn hiện tại của v2: 0.614 → 0.657 và 0.680 → 0.783.
   - **Chưa đưa vào notebook.**
6. **Đối thủ khó quá sớm sẽ gây hại** (đã thấy ở các round trước). Lịch commander tránh được việc này nhờ nhiễu 0.5 lúc đầu.

---

## 6. Câu hỏi còn mở và hướng đi gợi ý (chưa kiểm chứng; người dùng sẽ chọn việc)

1. **Đã trả lời: v4 không ổn định giữa các run.** Code giống `run_sim`; 4 run của họ `adv` cho H7 từ 0.770 đến 0.935. Lợi ích của `adv` so với `cmd_sched` trơn chưa được chứng minh. Muốn kết luận cần ≥ 4 run mỗi bên.
2. **Dạy đánh đối thủ đứng thủ** (hướng chính để sửa lỗi hedgehog/base):
   - Thêm một heuristic phòng thủ có phản đòn vào lịch đối thủ, ví dụ hedgehog hoặc một biến thể "hold + counter-attack" mới. Khi đó hedgehog mất vai trò held-out, nên cần một heuristic phòng thủ khác để đánh giá.
   - Hoặc tăng mạnh phạt hoặc tăng tỉ lệ đối thủ đứng thủ lúc train.
3. **Đưa bước S (chọn checkpoint bằng bộ commander/crescent/lanchester) vào notebook.** Phải trừ thời gian validation vào ngân sách 60 phút.
4. **Đồng bộ kết quả vào repo:** đưa `kaggle_sim` (script và `eval.json`, không đưa file .pt lớn) và `v16_lessons` vào `RL/RL`. Chỉ commit khi người dùng yêu cầu.
5. **Đấu với nhóm khác:** chạy lại `duel_ndm/duel.py` (lần trước chưa ra `duel.json`). Nên thêm các run `cmd_sched+adv` và `v4nb` vào danh sách `OURS`.
6. **Cập nhật báo cáo KSE** (`main.tex`) với lịch commander, `adv`, argmax và phần hạn chế khi gặp đội đứng thủ.
