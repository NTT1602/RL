# Các trick cho MAT-Dec

Thư mục này thử từng trick một trên bản MAT-Dec cơ bản. Bản cơ bản [../matdec/matdec.py](../matdec/matdec.py) giữ nguyên để bạn tự phát triển tiếp. Mỗi trick ở đây là một khóa trong `CFG` của [matdec_tricks.py](matdec_tricks.py); mặc định tắt hết. Trong code, chỗ nào thuộc trick nào đều được đánh dấu `# [trick: <tên>]`, nên chỉ cần tìm theo tên.

Kết quả tự sinh nằm ở **[RESULTS.md](RESULTS.md)**: bảng điểm, chẩn đoán hội tụ và trick được ghép. Số liệu chi tiết ở `runs/summary.json`, còn mỗi run có thư mục riêng `runs/<trick>_s<seed>/` gồm `history.json`, `eval.json` và checkpoint cuối.

## Thí nghiệm được chạy thế nào

- **Giai đoạn 1.** Mỗi trick bật một mình, so với `baseline` (MAT-Dec cơ bản). Có 12 cấu hình × 4 seed × 20 phút CPU, chạy 3 run song song. Điều kiện này giống hệt lần chạy MAT-Dec cơ bản và thang ablation trong `rl_ablation/`.
- **Đánh giá.** Dùng `rl_ablation/eval_ladders.py`: 16 ván mỗi đối thủ trên seed riêng (31_415_000 + k), không trùng với seed lúc train.
  - **Thang** là trung bình điểm S_B gặp Random, aggr@0.5, aggr@0.2 và aggr@0.1. Ví dụ aggr@0.1 là heuristic focus-fire có 10% hành động ngẫu nhiên.
  - Cột **base** chỉ dùng để báo cáo. Theo luật, base không được dùng cho train, chọn mô hình hay validation.
- **Chọn trick để ghép.** Một trick được chọn nếu Δ thang ≥ +0.02 so với baseline. Nếu ít hơn 2 trick đạt, lấy 2 trick có Δ dương lớn nhất. Trong mỗi nhóm loại trừ chỉ lấy một trick: (`self_play`, `curriculum`) cùng đổi đối thủ, và (`lr_x3`, `epochs8`) cùng tăng cỡ bước cập nhật.
- **Giai đoạn 2.** Chạy `combo` gồm các trick đã chọn, 6 seed × 20 phút. Điểm combo hơi lạc quan vì dùng chính các seed đánh giá đó để chọn (winner's curse).

**Cách đọc Δ:** RESULTS.md có ghi SE, là sai số chuẩn của Δ. Lần chạy cơ bản cho thấy chênh lệch giữa các seed rất lớn: thang 0.76–0.86, base 0.50–0.94. Vì vậy với 4 seed, Δ nhỏ hơn khoảng 2·SE chỉ nên coi là "chưa rõ", chưa phải "có tác dụng".

## Các trick, lý do thử và cần nhìn gì

| trick | thay đổi | lý do thử | nhìn gì trong kết quả |
|---|---|---|---|
| `critic_sub` | critic chỉ học trên 1/4 số minibatch | Phần cập nhật chiếm phần lớn thời gian mỗi vòng, chủ yếu là critic (nó xử lý cả 81 token, trong khi actor chỉ học 25% số quân). Critic học ít hơn thì có nhiều vòng PPO hơn trong 20 phút. | cột *vòng* phải tăng; EV có giảm không |
| `state_token` | thêm vào critic một token tóm tắt bản đồ 45×45 | Token hiện chỉ là ô nhìn 13×13 nên critic không biết vị trí quân, vùng xanh/đỏ hay quân địch ngoài tầm nhìn. Đây là ý "global state" của MAPPO, đưa vào dưới dạng token. | EV cao hơn → advantage tốt hơn → thang |
| `valuenorm` | critic học return đã chuẩn hóa (mean/std chạy, có debias) | Bài báo MAPPO thấy ValueNorm/PopArt là một trong các yếu tố quan trọng nhất. Reward kit có thang lớn (+5 khi giết, −1 khi chết). | EV, v_loss, độ ổn định giữa các seed |
| `epochs8` | 8 epoch PPO thay vì 4 | Ở bản cơ bản KL mỗi vòng chỉ khoảng 0.005–0.013 và clipfrac thấp, tức mỗi lô dữ liệu được tận dụng chưa hết. | KL và clipfrac tăng; vòng chậm hơn |
| `lr_x3` | lr actor 9e-4, critic 1.5e-3 | Cũng là tăng cỡ bước, nhưng không tốn thêm thời gian như `epochs8`. | KL tăng; entropy giảm nhanh hơn |
| `all_agents` | actor học trên 100% quân thay vì 25% | Kiểm tra lại giả định "81 quân cho mẫu gần giống nhau nên 25% là đủ". | nhiều mẫu hơn nhưng ít vòng hơn: cái nào thắng? |
| `time_penalty` | −0.005 cho mỗi quân còn sống mỗi bước | Một seed của bản cơ bản hòa base ở 500 bước (giết 88% nhưng không chốt). Phạt thời gian đẩy policy kết thúc ván. Lưu ý: trong `rl_ablation`, đổi cả reward sang kiểu S_B thì làm tụt điểm; ở đây chỉ thêm đúng một thành phần. | độ dài ván gặp base (`runs/*/eval.json`, `len_median`), số ván hòa |
| `team_reward` | r_i ← 0.5·r_i + 0.5·trung bình reward của đội | Gán công (credit assignment): quân chịu đòn cho đồng đội giết vẫn được thưởng. | thang, đặc biệt aggr@0.1 (cần phối hợp) |
| `entropy_decay` | hệ số entropy giảm tuyến tính 0.01 → 0 | Entropy cuối vẫn khoảng 1.7, policy còn rất ngẫu nhiên. | entropy cuối thấp hơn; có bị sập sớm không |
| `self_play` | đối thủ gồm Random và tối đa 6 bản sao đóng băng của chính mình (3 phút một bản, 30% đấu bản mới nhất) | Sau khoảng 10 phút, term40 khi gặp Random đã đạt 0.99, nên đối thủ Random không còn dạy được gì. | thang, nhất là aggr@0.1 |
| `curriculum` | đối thủ là heuristic aggressive với tỉ lệ hành động ngẫu nhiên `noise`. Bắt đầu 1.0, giảm 0.1 khi điểm trung bình 24 ván > 0.75, tăng lại khi < 0.4 | Trong `rl_ablation`, league heuristic đầy đủ làm tụt điểm vì đối thủ quá mạnh nên tín hiệu thưa. Curriculum tự chỉnh độ khó để luôn thắng khoảng một nửa. | `noise` cuối (cột ghi chú); thang. Heuristic là của mình, không phải base, nên hợp lệ. |

**Ghi chú:** curriculum dùng heuristic làm *đối thủ*, không phải để bắt chước. Đây vẫn là RL thuần.

## Chạy lại / tự thêm trick

```bash
# một trick, một seed (trong container: BZ_LEAGUE_DIR=/t/work)
python matdec_tricks.py valuenorm 1 20 runs
# cấu hình tùy ý, không cần khai báo trong TRICKS: đặt tên mới + JSON override
python matdec_tricks.py my_test 1 20 runs '{"valuenorm": true, "epochs": 6, "time_coef": 0.002}'
# cả pipeline (resumable: run nào xong rồi thì bỏ qua)
MINUTES=20 CONC=3 SEEDS=1,2,3,4 python run_all.py runs
TRICKS=baseline,my_trick python run_all.py runs    # chỉ một số trick
# đánh giá + tổng hợp
CONC=3 EPISODES=16 python ../rl_ablation/eval_ladders.py runs && python aggregate.py runs
```

**Thêm một trick mới:**
1. Thêm khóa vào `CFG` với giá trị mặc định là tắt.
2. Cài logic vào chỗ thích hợp và đánh dấu `# [trick: tên]`.
3. Thêm một dòng vào `TRICKS`, và vào `DESC` trong `aggregate.py` để có mô tả trong bảng.

**Mẹo khi phát triển:**
- Smoke test bằng `'{"rollout_len": 8}'` với 0.7 phút: chạy đủ một vòng PPO trong chưa tới 1 phút.
- Mỗi dòng log có `collect / values / update` (giây). Nhìn vào đó để biết thời gian đi đâu trước khi tối ưu tốc độ.

## Các vòng thí nghiệm

| vòng | thiết kế | kết quả | phân tích |
|---|---|---|---|
| 1: 11 trick trên MAT-Dec cơ bản | README này | [RESULTS.md](RESULTS.md) | [ANALYSIS.md](ANALYSIS.md) |
| 2: 10 trick trên combo vòng 1 | [ROUND2.md](ROUND2.md) | [round2/RESULTS.md](round2/RESULTS.md) | [ANALYSIS2.md](ANALYSIS2.md) |
| 3: 19 trick kèm lý thuyết, có bước xác nhận trên seed mới | [ROUND3.md](ROUND3.md) | [round3/RESULTS.md](round3/RESULTS.md) | [ANALYSIS3.md](ANALYSIS3.md) |
| 4: chạy dài 180 phút, đường học (hội tụ) và 4 ý tưởng "chậm mà chắc" | [ROUND4.md](ROUND4.md) | [round4/RESULTS.md](round4/RESULTS.md) | [ANALYSIS4.md](ANALYSIS4.md) |
