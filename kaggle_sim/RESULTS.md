# Mô phỏng Kaggle 60 phút trên GPU local (RTX 3050), 08–09/12/2026

## Thiết lập

| Mục | Giá trị |
|---|---|
| Ngân sách | Easy 315 + Hard 840 iteration PPO, bằng với số iteration notebook đạt được trên Kaggle GPU (~2.85 s/it) |
| Notebook gốc | `MatDec_final` v2: gate entropy<1 → đối thủ Random + aggr@0.5/0.2, chọn snapshot tốt nhất |
| Easy | Chỉ các run `final_*` train cả Easy; mọi run khác chỉ train Hard |
| Đánh giá | Hard, ta cầm red, seed validation 64M, 20 ván mỗi đối thủ, `sb_term` |
| H7 | Trung bình 7 heuristic: aggr@0.1, teacher, commander, crescent, lanchester, hedgehog, zoneeco |
| win7 | Tỉ lệ thắng trung bình trên 7 heuristic đó |
| Base | Chỉ để báo cáo, không dùng để chọn |

Bảng đầy đủ theo từng run: `summary.txt`. Tạo lại bằng `python agg_sim.py` trong `bz_work/kaggle_sim`.

## Kết quả theo biến thể (trung bình theo seed; trong ngoặc là H7 từng seed)

| Biến thể | n | H7 | win7 | base | Ghi chú |
|---|---|---|---|---|---|
| **final (v2 hiện tại)** | 3 | 0.661 (0.784, 0.776, 0.422) | 0.68 | 0.956 | Seed 2000 yếu |
| big_actor (64 kênh / 256 hidden) | 2 | 0.685 (0.774, 0.595) | 0.71 | 0.955 | Không hơn final cùng seed |
| strong_gated (thêm heuristic mạnh sau gate) | 2 | 0.575 (0.706, 0.444) | 0.58 | 0.956 | crescent 0.57 nhưng lanchester/hedgehog sụp, entropy cuối 0.94/1.45 |
| lr_anneal | 2 | 0.465 (0.477, 0.452) | 0.45 | 0.949 | Tệ hơn |
| strong_late (heuristic mạnh sau gate +200 it) | 2 | 0.405 (0.377, 0.433) | 0.38 | 0.951 | Tệ hơn |
| v1 (chỉ đối thủ Random) | 2 | **0.063** | 0.00 | 0.935 | Thua mọi heuristic, nhưng vẫn ~0.93 vs base |
| mixed_early (aggr mix ngay từ it 1) | 2 | **0.787** (0.839, 0.735) | **0.83** | 0.962 | Tốt nhất về trung bình; cùng seed: +0.055 / −0.041 so với final |
| no_mask | 2 | 0.667 (0.760, 0.574) | 0.69 | 0.938 | Gate đến muộn (~240 it), điểm cuối tương đương |
| no_attn (critic không attention) | 2 | 0.437 (0.265, 0.608) | 0.42 | 0.959 | Tệ hơn |
| no_combo (bỏ team_mix/time_coef/critic_every) | 2 | 0.448 (0.382, 0.514) | 0.43 | 0.947 | Tệ hơn |

## Kết luận

1. **Không ứng viên nào thắng final ở cả 2 seed.** Vì vậy notebook final **không đổi**.
2. Đổi đối thủ sau gate là thành phần quyết định:
   - v1 → v2 nâng H7 từ 0.06 lên 0.66.
   - Base không phát hiện được khác biệt này (0.935 so với 0.956).
3. Transformer critic và combo1 có ích ở ngân sách thật: bỏ một trong hai thì H7 giảm khoảng 0.2.
4. **mixed_early** (bỏ gate, trộn aggr ngay từ đầu) là hướng hứa hẹn nhất, nhưng mới có n=2 và chỉ hơn ở 1 trong 2 seed.
   - Kết quả này trái với các vòng CPU 20 phút trước đây. Lý do: ở đó policy chưa từng qua bước chuyển pha.
   - Cần thêm seed để xác nhận.
5. Phương sai giữa các seed rất lớn: final dao động 0.42–0.78. Đối thủ khó nhất là crescent, final chỉ đạt 0.18.

## Bổ sung 09/12: curriculum PFSP (`pfsp_curr`, 3 seed, cùng seed train với final)

### Cách hoạt động
1. Sau gate, đối thủ giống final.
2. Mở khoá commander, crescent và lanchester ở nhiễu 0.5 khi thắng aggr@0.2 từ 80% trở lên (30 ván gần nhất).
3. Với từng heuristic mạnh:
   - thắng từ 60% trở lên trong 20 ván → giảm nhiễu 0.1;
   - thắng dưới 30% → tăng nhiễu 0.1 (tối đa 0.8).
4. 50% số ván dành cho nhóm heuristic mạnh, chọn theo PFSP-var (ưu tiên đối thủ có tỉ lệ thắng gần 50%).
5. Mỗi khi curriculum khó lên, bản snapshot tốt nhất được tính lại từ đầu.

### Kết quả H7

| | seed 0 | seed 1000 | seed 2000 | Trung bình | Thắng heuristic |
|---|---|---|---|---|---|
| final | 0.784 | 0.776 | 0.422 | 0.661 | 0.68 |
| pfsp_curr | 0.775 | 0.749 | 0.746 | **0.757** | 0.80 |

### Theo từng đối thủ

| Đối thủ | final | pfsp_curr |
|---|---|---|
| crescent | 0.18 | **0.92** |
| lanchester | 0.60 | 0.84 |
| zoneeco | 0.66 | 0.80 |
| hedgehog (held-out) | 0.72 | **0.29** (0.75 / 0.06 / 0.06) |
| **base** | 0.956 | **0.718** (0.256 / 0.983 / 0.915) |

### Nhận xét
- **Ổn định giữa các seed hơn hẳn final.** Không có seed nào sụp.
- **Policy trở nên thụ động.**
  - Ván kéo dài: gặp Random mất 128–147 bước, final chỉ khoảng 40.
  - Gặp base, seed 0 và seed 2000 thường hết 500 bước mà không phân thắng bại. Riêng seed 0 chỉ thắng base 20% số ván.
  - Hedgehog là đối thủ phòng thủ theo đội hình, và cũng là heuristic không có trong lúc train. pfsp_curr thua nó ở 2/3 seed.
- **Entropy cuối run vẫn cao, khoảng 1.1–1.2**: curriculum giữ policy ở sát ngưỡng khó, nên nó không hội tụ hẳn.
- **Curriculum có lúc đạt nhiễu 0.0** cho cả 3 heuristic, rồi dao động quanh mức 0.0/0.1.
- **Kết luận: không dùng cho bài nộp.** Base là một dòng điểm chính thức, nên sự thụ động này là rủi ro thật.

## Bổ sung 09/12: `pfsp_passive` (pfsp_curr + đối thủ thụ động hold@0.0, greenhold@0.0 trong pool)

Mục đích: thêm đối thủ đứng yên để phạt kiểu chơi thủ.

| | seed 0 | seed 1000 | seed 2000 | Trung bình |
|---|---|---|---|---|
| H7 | 0.787 | 0.793 | 0.662 | **0.747** |
| base (term) | 0.987 | 0.910 | 0.703 | 0.866 |
| hedgehog | 0.071 | 0.287 | 0.182 | 0.18 |
| Số bước một ván khi gặp base | 129 | **500** | **500** | |
| Số bước một ván khi gặp hedgehog | 500 | 485 | 491 | |

Vẫn mạnh trước crescent (0.90).

**Nhận xét:**
- Đối thủ thụ động **không chữa được** sự thụ động. Gặp base, seed 1000 và 2000 vẫn hết 500 bước.
- Gặp hedgehog, cả 3 seed kéo dài khoảng 500 bước, tệ hơn pfsp_curr.
- Nguyên nhân có thể: `hold` không bắn trả. Vì vậy ăn nó được bao nhiêu quân cũng không dạy policy cách tấn công một đội hình biết phản công.

**Kết luận: không dùng.**

## Bổ sung 09/12: `v3` (thu thập bất đồng bộ, notebook MatDec_final_v3)

Thiết lập: giữ số vòng giống Kaggle (Hard 840), 2 seed.

| | final (3 seed) | v3 (2 seed) |
|---|---|---|
| Vòng mở gate | 98 / 119 / 125 | **194 / 201** |
| KL trung bình sau gate | ~0.005 | ~0.010–0.015 |
| H7 | 0.661 (0.784 / 0.776 / 0.422) | 0.567 (0.554 / 0.580) |
| base | 0.956 | 0.948 |

**Nhận xét:**
- Rollout bị cũ một vòng nên bước chuyển pha **đến chậm khoảng 80 vòng**, và KL tăng gấp khoảng 2 lần.
- Tính theo cùng số vòng, v3 kém hơn final.
- Trên Kaggle, v3 chạy nhanh hơn khoảng ×1.25 (đo local), tức khoảng 1050 vòng thay vì 840. Mức tăng này vẫn **không bù được** 80 vòng chuyển pha bị trễ, cộng với ít thời gian luyện hơn ở pha sau.

**Kết luận:**
- Async chỉ dùng để đo thời gian.
- Bài nộp giữ bản đồng bộ (final v2, hoặc v3 với `ASYNC_COLLECT=False`).
- Muốn tăng tốc mà không bị cũ, có thể giữ thu thập đồng bộ và chỉ giữ phần gom lô cho đối thủ trong `cell_parallel`.

## So sánh với log Kaggle của người dùng (final, cùng seed train)

| | Kaggle | final_o0 local | final_o1000 | final_o2000 |
|---|---|---|---|---|
| Hard gate it | 117 | 125 | 98 | 119 |
| hard→hard vs base, death% | 42.4 | 48.2 | 26.7 | 58.5 |
| easy→easy vs base, death% | 51.1 | 54.3 | 57.6 | 54.1 |
| easy→hard vs base, death% | 60.2 | 64.1 | 61.4 | 63.6 |

Kaggle đánh giá trên `EVAL_SEED` với 50 ván (cột easy 20 ván); local dùng seed 64M với 20 ván. Hai bên khớp trong mức nhiễu.
