# Round 6: bỏ qua cold start bằng bắt chước heuristic mạnh, rồi PPO đấu strong league

## Vấn đề

- MAT-Dec học từ đầu mất khoảng 100 vòng PPO để qua "bước nhảy pha". Trước đó policy còn thụ động.
- Cho gặp đối thủ khó trước bước nhảy làm policy thụ động hẳn: thất bại 7/7 cấu hình ở các round 2–4.
- Thứ RL còn thiếu so với heuristic mạnh là **dồn đòn có phối hợp** (focus fire không cần liên lạc). Ở round 4 tốt nhất mới đạt 0.15–0.30 trước commander/crescent/lanchester, trong khi lanchester cầm đỏ đạt 0.95 trước teacher.

## Ý tưởng

1. **DAgger từ lanchester** (heuristic của mình, không phải base) trong 8 phút đầu.
   - Teacher lái phần lớn env lúc đầu, sau đó student tự lái dần (beta 1 → 0.2).
   - Mọi trạng thái đi qua đều được gán nhãn bằng hành động của teacher.
   - Đối thủ lấy từ strong league, nên trạng thái giống lúc train.
   - Kết quả: policy có ngay quy ước focus fire của lanchester, bỏ qua khoảng 100 vòng cold start.
2. **Critic warm-up 5 vòng**: chỉ học critic, actor giữ nguyên trọng số BC. Critic ngẫu nhiên cho advantage nhiễu, sẽ phá policy BC ngay ở vài vòng đầu.
3. **Kickstarting** (Schmitt et al. 2018): actor loss cộng thêm ks · CE(hành động của teacher). ks giảm tuyến tính từ 1 về 0 ở phút 30. Mục đích: giữ policy gần teacher khi critic còn yếu, rồi thả dần cho RL tự vượt teacher.
4. **Strong league từ vòng RL đầu tiên.** Gồm PFSP p(1−p), Random 10%, aggr@0.5/0.2, commander/crescent/lanchester ở noise 0.5/0.3/0.1/0. Lý do đối thủ khó hỏng trước đây là policy thụ động; giờ policy đã biết đánh.
5. Sau BC, điểm PFSP được xóa vì các ván BC chủ yếu do teacher chơi.

## Cấu hình (combo1 + những thứ trên, 120 phút, seed 1 và 2)

| tên | khác nhau | câu hỏi |
|---|---|---|
| `ks_lanchester` | DAgger + critic warm-up + kickstarting | cấu hình chính |
| `bc_lanchester` | chỉ DAgger + critic warm-up, không kickstarting | KS có cần không, hay PPO tự giữ được? |
| `ks_soft` | như ks_lanchester, label smoothing 0.3 thay vì 0.05 | entropy tụt về ~0.05 (thấy ở smoke test, và ở rung kickstart của rl_ablation: entropy 0.3, độ dốc ≈ 0). Nhãn mềm hơn có giữ được khám phá để RL vượt teacher không? |

So sánh với round 5 (`strong_gated`, `strong60`, `strong_early`: cùng strong league, không BC, 180 phút) và round 4 (`baseline`, `late_mixed60`), trên cùng seed đánh giá.

## Đánh giá

Dùng `eval_strong.py`:
- Các checkpoint gần phút 10 (≈ policy BC thuần), 30, 60, 90, và checkpoint cuối.
- Chọn checkpoint trên seed 65M, chỉ đấu với đối thủ phía train: teacher, commander, crescent, lanchester.
- Báo cáo trên seed 64M (20 ván): mọi heuristic, gồm cả hedgehog và zoneeco (giữ riêng, không train), và base (chỉ báo cáo).

## Dự đoán (ghi trước khi chạy)

- Ở phút 10, policy BC đã thắng teacher trên 0.8 và commander/crescent/lanchester trên 0.3, tức tốt hơn mọi run cũ ở phút 180.
- `bc_lanchester` có thể tụt trong 10–20 phút RL đầu (policy bị PPO kéo lệch), rồi hồi lại.
- `ks_soft` có entropy cao hơn hẳn. Nếu RL vượt được teacher thì sẽ là ở cấu hình này.
- Rủi ro: entropy sụp làm điểm phẳng ở đúng mức teacher (như rung kickstart cũ).
