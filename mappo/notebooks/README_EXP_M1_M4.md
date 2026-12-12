# Kế hoạch 4 Thí Nghiệm MAPPO Subtask B (`m1` – `m4`)

Áp dụng trực tiếp các bài học thực nghiệm đã kiểm chứng từ nhánh Value-Based (`sp70_qmix` H7=`0.9269` & thắng 79–1 top 4 MAPPO `v20–v25`, `vdn_exp1` bất bại 100% nội bộ) vào nền `MAPPO v26` (`TacticalMAPPOActor` 357k + Exact VFlip + Hard-First `9.5m Easy / 48.5m Hard`).

## Phân công chạy song song (Kaggle T4 + Local RTX 3050)

| Mã | Nơi chạy | File | Khác biệt cốt lõi so với `v26` |
|---|---|---|---|
| **`m1`** | **Kaggle T4 (58m)** | `mappo/notebooks/a-policy-based-m1-v26-base.ipynb` | Giữ nguyên 100% `v26` gốc (`dead=-0.45`, `survival=0.06`, `SP 70→75%` từ 20%, `T ∈ [1.0..0.55]`) làm mốc đối chuẩn |
| **`m2`** | **Kaggle T4 (58m)** | `mappo/notebooks/a-policy-based-m2-twophase-etax.ipynb` | Giữ `TacticalMAPPOActor` + Exact VFlip + `argmin+ks` của `v26`, **đổi sang Two-Phase 50/50** (Phase 1 `4–50%`: `85→75%` Adaptive-5-Heur + `15→25%` SP; Phase 2 `50–100%`: `65%` SP + `35%` Adaptive-5-Heur), **`dead=-0.15`, `survival=0.0`, thêm `etax = 0.010 → 0.014`** (phạt % địch còn sống mỗi bước), mở rộng `T ∈ (1.0, 0.70, 0.50, 0.35, 0.20)`, giữ nguyên Easy `9.5m` chuẩn `v22/v24` |
| **`m3`** | **Local RTX 3050 (`bzgpu`)** | Chạy local (Hard 48.5m) | Công thức tối giản sạch kiểu `sp70_qmix`: `dead=-0.10`, `mix=0.50`, `survival=0.0`, `etax=0.010→0.014`, bỏ `argmin/ks` nặng (chỉ giữ `focus=0.15`), Two-Phase 50/50 (`65%` SP), `T` xuống `0.20` |
| **`m4`** | **Local RTX 3050 (`bzgpu`)** | Chạy local (Hard 48.5m) | Công thức `m2` + **bổ sung heuristic cục bộ `SpearheadPolicy`** (khối đâm trung tâm tập trung hỏa lực mô phỏng `vdn_exp1`/`mappo_hard`, 100% local `13×13×7`) vào pool 6 heuristic + `entropy_end=0.0005` |

## Ghi chú cho bạn chạy `m1` & `m2` trên Kaggle
- Cả 2 notebook đều giữ nguyên **100% cấu trúc 24 cell chuẩn starter kit** (`SMOKE_TEST = False`), chỉ thay đổi các cell editable `[9, 10, 12, 14, 15]` (`m2` chỉ đổi `[10, 14, 15]` so với `v26`).
- Khi chạy xong Kaggle T4, gửi lại `mappo_easy.pt`, `mappo_hard.pt`, và `results_A.json` để đánh đồng nhất trên 64M H7 + H2H với `m3`, `m4`, dàn QMIX/VDN và 4 model đội đối thủ.
