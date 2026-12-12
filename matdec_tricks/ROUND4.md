# Vòng 4: chạy dài để xem MAT-Dec hội tụ ở đâu

Vòng 1–3 đều train 20 phút. [ANALYSIS3.md](ANALYSIS3.md) kết luận rằng dò siêu tham số ở 20 phút đã chạm trần nhiễu. Vòng này hỏi hai câu khác:

1. **Baseline hội tụ ở đâu, và lúc nào?** Sau 20 phút, thang, aggr@0.1 và base có còn tăng không, hay đã phẳng?
2. **Những ý tưởng "chậm lúc đầu nhưng mạnh về sau" có thắng khi được chạy đủ lâu không?** Bốn ý tưởng được thử: giảm dần LR, đối thủ khó hơn, self-play, mạng lớn hơn. Ở 20 phút, các ý tưởng loại này đều thua hoặc hoà. Có thể chúng chỉ cần thêm thời gian.

Kết quả sẽ có ở [round4/RESULTS.md](round4/RESULTS.md), kèm đồ thị `round4/curves.png`.

## Quy trình

- **Thời lượng:** mỗi run train **180 phút CPU**, gấp 9 lần vòng 1–3 và gấp 3 lần ngân sách của notebook. Vẫn 3 run song song, 4 luồng mỗi run, như các vòng trước.
- **Checkpoint:** lưu mỗi 5 phút. Checkpoint đầu tiên sau mỗi mốc **10, 20, 40, 60, 90, 120, 150 phút**, cùng checkpoint cuối, được đánh giá đúng như vòng 1–3: 16 ván/đối thủ, seed cố định, base chỉ để báo cáo.
- **Đánh giá chạy nền ngay trong lúc train** (1 tiến trình), để không phải chờ khoảng 3 giờ đánh giá sau cùng. Tải thêm này gần như không đổi suốt vòng, nên mọi run chịu như nhau. Hệ quả: điểm ở mốc 20 phút sẽ hơi thấp hơn vòng 1–3, vì mỗi run được ít vòng PPO hơn một chút.
- **Số run:** 12 run. Baseline 4 seed, mỗi cấu hình còn lại 2 seed. Mỗi đợt 3 run trộn các cấu hình khác nhau.
- **Cách đọc "đã hội tụ":** so thang ở một mốc với checkpoint cuối **trong cùng run** (ghép cặp theo seed). Nếu thay đổi từ 120 phút đến cuối xấp xỉ 0, đường học đã phẳng từ 120 phút.
- **Không chọn, không ghép.** Vòng này chỉ mô tả đường học. Với 2 seed, so sánh giữa các cấu hình chỉ là gợi ý; chỉ khác biệt lớn (khoảng 0.1 trở lên) mới đáng tin, xem bảng số seed trong [ANALYSIS3.md](ANALYSIS3.md).
- **Lưu ý về đối thủ train:** `late_mixed60` train với aggr@0.5 và aggr@0.2, hai bậc có mặt trong thang. Vì vậy với cấu hình này, thước đo công bằng là **aggr@0.1 và base**, vì hai đối thủ đó chưa bao giờ xuất hiện lúc train.

---

## `baseline`: combo vòng 1, chạy dài

**Lý thuyết.**
- Với learning rate cố định, SGD/Adam không hội tụ về một điểm mà dao động trong một vùng quanh điểm tối ưu. Kích thước vùng tỉ lệ với LR nhân phương sai gradient (Robbins & Monro 1951; Mandt et al. 2017).
- Đối thủ train (Random) cố định, nên với learner bài toán gần như dừng (stationary). PPO sẽ cải thiện cho đến khi thắng Random gần như mọi ván.
- Sau điểm đó, tín hiệu học chỉ còn đến từ shaping: hạ địch nhanh hơn, chết ít hơn. Advantage nhỏ dần, nên tiến bộ chậm lại.
- Thang lại đo **tổng quát hoá** sang các đối thủ chưa gặp lúc train. Train rất lâu với một đối thủ yếu có thể **quá khớp** với kiểu chơi của nó, nên aggr@0.1 có thể đi ngang hoặc giảm về cuối.

**Dự đoán:**
- thang ở 20 phút khoảng 0.84;
- thang ở 60 phút khoảng 0.87;
- phẳng từ khoảng 90 phút, cuối khoảng 0.88, và thay đổi từ 120 phút đến cuối nằm trong ±0.02;
- aggr@0.1 tăng từ khoảng 0.5 lên khoảng 0.6;
- base phẳng ở 0.92–0.95;
- entropy tiếp tục giảm (1.75 lúc 20 phút, khoảng 1.3 lúc cuối).

## `lr_anneal`: LR giảm tuyến tính về 0 trong 180 phút

**Lý thuyết.**
- Muốn hội tụ về một điểm, cần bước học giảm dần: $\sum \alpha_t = \infty,\ \sum \alpha_t^2 < \infty$ (Robbins & Monro). Giảm tuyến tính về 0 là mặc định của PPO trong Atari/MuJoCo (Schulman et al. 2017; Huang et al. 2022, "37 implementation details").
- Ở cuối quá trình, LR nhỏ làm policy ít "rung" hơn, nên checkpoint cuối ít phụ thuộc may rủi của vài vòng PPO cuối.
- Vì đối thủ cố định, việc đóng băng dần không gây hại như trong self-play.
- Ở 20 phút (vòng 3): +0.015, không có ý nghĩa thống kê. Nhưng khi đó LR giảm về 0 ngay trong 20 phút. Lần này, ở phút 60, LR vẫn còn 2/3.

**Dự đoán:**
- bám baseline đến khoảng 90 phút, sau đó phẳng hơn;
- checkpoint cuối ≈ baseline +0.01 đến +0.02;
- **độ lệch giữa các seed ở checkpoint cuối nhỏ hơn baseline.**

## `late_mixed60`: Random 60 phút đầu, sau đó Random + aggr@0.5 + aggr@0.2

**Lý thuyết.**
- Curriculum learning (Bengio et al. 2009): học cái dễ trước, cái khó sau.
- Khi gần như thắng mọi ván với Random, advantage gần 0 và tín hiệu học cạn dần. Đối thủ khó hơn mang lại tín hiệu mới.
- Ở vòng 2–3, cả 4 cấu hình đối thủ khó hơn đều thua baseline, kể cả `late_mixed` đổi ở phút 10. Cách hỏng là policy trở nên bị động, ván kéo đến hết giờ.
- Giả thuyết của vòng này: lỗi nằm ở **thời điểm**. Ở phút 10 policy còn yếu, gặp đối thủ mạnh thì học cách né. Đến phút 60, policy đã biết tấn công cùng nhau, nên đối thủ khó hơn sẽ dạy nó đánh tốt hơn thay vì dạy nó trốn.
- Trước phút 60, cấu hình này giống hệt baseline cùng seed.

**Dự đoán:**
- thang tụt một chút ngay sau phút 60 (giai đoạn thích nghi);
- đến cuối, aggr@0.1 **cao hơn** baseline khoảng 0.05, base thì không chắc;
- vì 4/4 lần trước đều thất bại, mình chỉ đặt khoảng **40%** khả năng nó thắng baseline ở aggr@0.1.

## `late_self60`: Random 60 phút đầu, sau đó Random + bản sao của chính mình

Từ phút 60, cứ mỗi 10 phút lưu một bản sao đóng băng của actor, giữ 6 bản gần nhất, tức một cửa sổ 60 phút. Đối thủ được chọn ngẫu nhiên giữa Random và các bản sao; bản mới nhất được chọn 30% số lần.

**Lý thuyết.**
- Self-play là một curriculum tự động: đối thủ mạnh lên cùng tốc độ với learner (Tesauro 1995; Silver et al. 2017).
- Đấu với **nhiều bản sao cũ** thay vì chỉ bản mới nhất giúp tránh vòng lặp "kéo, búa, bao" và tránh quá khớp với chính mình (Bansal et al. 2018). Đây là ý của fictitious self-play (Heinrich & Silver 2016): trả lời tốt nhất trước *trung bình* các chiến lược cũ thì hội tụ về cân bằng Nash trong trò chơi tổng bằng không hai người.

**Rủi ro ở bài này.**
- Engine không đối xứng: đỏ đi trước. Bản sao chơi bên xanh, với observation của bên xanh, nên sức mạnh của nó khác khi ở bên đỏ.
- Chiến lược thắng chính mình chưa chắc thắng heuristic, vì các trò chơi thực tế có nhiều chu trình không bắc cầu (Balduzzi et al. 2019).
- Self-play bật từ đầu ở vòng 1 cho −0.28.

**Dự đoán:**
- thang thấp hơn baseline khoảng 0.05;
- nhiều ván hết giờ hơn (hai policy giống nhau dễ giằng co);
- có thể nhỉnh hơn ở base;
- khả năng thắng baseline khoảng **25%**.

## `big_actor`: actor gấp đôi (64 kênh, hidden 256)

**Lý thuyết.**
- Với một ngân sách tính toán cố định, có một kích thước mô hình tối ưu, và kích thước đó **tăng theo ngân sách** (Kaplan et al. 2020; Hoffmann et al. 2022). Mô hình nhỏ thắng khi ngân sách nhỏ, mô hình lớn thắng khi ngân sách lớn.
- Trong RL on-policy, mạng lớn hơn thường giúp ở mức vừa phải (Andrychowicz et al. 2021).
- Gấp đôi số kênh làm số phép tính của các lớp conv giữa và lớp fc tăng khoảng 4 lần. Mỗi vòng PPO sẽ chậm hơn khoảng 2–3 lần, vì phần critic và thu thập dữ liệu không đổi.
- Vì vậy ở phút 180, `big_actor` chỉ có số vòng cập nhật tương đương baseline ở khoảng phút 60–90.
- Policy nộp bài vẫn là $(N,13,13,7) \to (N,21)$, nên mạng lớn hơn không vi phạm luật.

**Dự đoán:**
- thấp hơn baseline ở mọi mốc so theo **thời gian**;
- nếu so theo **số vòng PPO** thì ngang hoặc hơn;
- điểm cắt nhau, nếu có, nằm sau 180 phút;
- khả năng thắng baseline ở checkpoint cuối khoảng **20%**.

## Không thử ở vòng này, và vì sao

| ý tưởng | lý do |
|---|---|
| batch lớn hơn (`agent_frac` 0.5) | lý thuyết gradient noise scale (McCandlish et al. 2018) nói batch lớn có lợi hơn về cuối. Bị bỏ vì thiếu chỗ: thêm 2 run nghĩa là thêm 3 giờ. Ứng viên đầu tiên cho vòng sau. |
| self-imitation learning | cần cài thêm một buffer return theo từng quân. Đáng làm nếu đường học cho thấy baseline đã phẳng. |
| tiếp tục train từ checkpoint của vòng trước | trainer không lưu trạng thái optimizer và critic, chỉ lưu actor. |

## Tài liệu tham khảo

- Robbins & Monro (1951). A stochastic approximation method.
- Mandt, Hoffman & Blei (2017). Stochastic gradient descent as approximate Bayesian inference.
- Schulman et al. (2017). Proximal policy optimization algorithms.
- Huang et al. (2022). The 37 implementation details of proximal policy optimization (ICLR blog track).
- Bengio, Louradour, Collobert & Weston (2009). Curriculum learning.
- Tesauro (1995). Temporal difference learning and TD-Gammon.
- Silver et al. (2017). Mastering chess and shogi by self-play with a general reinforcement learning algorithm.
- Heinrich & Silver (2016). Deep reinforcement learning from self-play in imperfect-information games.
- Bansal et al. (2018). Emergent complexity via multi-agent competition.
- Balduzzi et al. (2019). Open-ended learning in symmetric zero-sum games.
- Kaplan et al. (2020). Scaling laws for neural language models.
- Hoffmann et al. (2022). Training compute-optimal large language models.
- Andrychowicz et al. (2021). What matters in on-policy reinforcement learning? A large-scale empirical study.
- McCandlish et al. (2018). An empirical model of large-batch training.

## Chạy lại

Trong container (code ở `/t/matdec_tricks`). Lệnh này chạy tiếp được nếu bị dừng giữa chừng: run đã xong được bỏ qua, checkpoint đã đánh giá cũng không đánh giá lại. Run đang chạy dở thì bị xoá và chạy lại từ đầu, vì trainer không lưu được trạng thái giữa chừng. Nếu khởi động lại máy, mỗi run dở có thể mất đến 3 giờ.

```
ROUND=4 MINUTES=180 CONC=3 EVAL_CONC_LIVE=1 EVAL_CONC=4 python -u run_all.py /t/matdec_tricks/round4/runs
```

Riêng phần đánh giá có thể chạy lại bằng `python eval_curve.py <runs_dir> --once`, và phần tổng hợp bằng `python aggregate4.py <runs_dir>`.
