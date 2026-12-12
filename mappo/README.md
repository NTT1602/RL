# MAPPO Development Archive (v1 → v26) — MAgent Battle-Zones

Thư mục này lưu trữ toàn bộ quá trình phát triển **MAPPO (Policy-Based MARL)** từ bản nền v1 đến v26, bao gồm toàn bộ các notebook, kết quả huấn luyện (`.pt`, `results_A.json`, training curves, log), các heuristic cục bộ dùng để huấn luyện, bộ đánh giá đối kháng/17 heuristic kèm keyframes, nhật ký `Progress.md` và mã nguồn báo cáo LaTeX.

> **Lưu ý về kích thước repo:** Các file `*_state.pt` (trạng thái optimizer/critic chỉ dùng nội bộ lúc train) và các model ngoài nhóm đã được lược bỏ để giữ repo nhẹ; toàn bộ model suy luận TorchScript (`mappo_easy.pt`, `mappo_hard.pt`) của mọi phiên bản đều được giữ đầy đủ.

## Cấu trúc thư mục

- `notebooks/`: Toàn bộ các phiên bản notebook MAPPO (`v1`, `v12–v18`, `v20–v26`, `v24-r3`, `A_policy_based.ipynb` bản mới nhất `v26`).
- `heuristics/`: Các module heuristic cục bộ (`13×13×7`) tách riêng gọn gàng:
  - `mappo_legacy_heuristics.py` (`v1–v11`): `aggressive`, `zone`, `slow_advance`, `formation`, `flank`, `retreat`, `hold`, `green_kiting`.
  - `mappo_tactical_heuristics.py` (`v12–v26`): `CommanderPolicy`, `BlitzPolicy`, `CrescentPolicy`, `LanchesterPolicy`, `BastionPolicy`, `CautiousCommanderPolicy`, kèm `VFLIP_ACTION`, `HFLIP_ACTION`, `action_mask_np`.
- `runs/`: Kết quả chạy đầy đủ trên Kaggle T4 và Local GPU từ `heuristic_kaggle_v1..v6`, `pfsp_kaggle_v9..v11`, `v12–v13` local GPU, đến `v19_kaggle .. v25_kaggle` và `v24_r3_kaggle`.
- `diagnostics/`: Toàn bộ script benchmark (đối kháng GPU-batched, 17 heuristic + Staff, telemetry giao tranh, smoke test), các file `.json` kết quả và ảnh `replays_*/` keyframes.
- `report/`: Mã nguồn LaTeX (`main.tex`) và biểu đồ PDF/PNG.
- `Progress.md`: Nhật ký kỹ thuật đầy đủ từng mốc thay đổi và số liệu thực nghiệm.

## Tóm tắt các mốc nổi bật (Hard & Easy)

| Phiên bản | Subtask A Staff (Easy / Hard / Transfer) | Hard 17-Heuristic (`H7 / All-17`) | Ghi chú nổi bật |
|---|---|---|---|
| **v19** (`runs/v19_kaggle`) | 90% (1,87) / 100% (2,87) / 76% (1,51) | `0,6586 / 0,8154` *(All-16)* | Nền tảng anti-collapse step-deterministic đầu tiên |
| **v20** (`runs/v20_kaggle`) | 100% / 100% (1,52) / 90% | — | `TacticalMAPPOActor` 357k + `dead=-0,25`, đội hình chặt (`std 6,9`) |
| **v22** (`runs/v22_kaggle`) | **100% (8,44) / 100% (4,37) / 100% (3,38)** | `0,3276 / 0,5518` *(All-16)* | Kỷ lục Subtask A `240/240`, Easy mạnh toàn diện (`H7 0,55 / All-16 0,75`) |
| **v23** (`runs/v23_kaggle`) | 100% (1,39) / 100% (2,69) / 86% (1,46) | `0,4941 / 0,7139` | Tích hợp `BlitzPolicy`, guardrail `18%` heuristic vá lỗi quên pha cuối |
| **v24** (`runs/v24_kaggle`) | **100% (5,24) / 100% (1,93) / 100% (3,75)** | `0,4813 / 0,6688` | **Easy vô địch Subtask B** (thắng `opp_mappo_easy` 67,5%, `opp_vdn_easy` 100%, transfer K/D 3,75) |
| **v24-r3** (`runs/v24_r3_kaggle`) | 0% / **100% (5,01)** / 22% | **`0,8628 / 0,8927`** | **Kỷ lục Hard Subtask A (K/D 5,01) & 17 heuristic** (95% `lanchester`, 90% `hedgehog` held-out, 100% `blitz`, 76% `vdn_pure_v2`, thắng toàn bộ `v20–v25`) |
| **v25** (`runs/v25_kaggle`) | 100% (1,30) / 100% (1,82, len `82,4`) / 82% | `0,2656 / 0,5000` | Phalanx trung tâm mở màn `open_adv 82–84%`, `vis_stay 3,2%`, lần đầu thắng `opp_hard_zip` |
| **v26** (`notebooks/a-policy-based-v26.ipynb`) | *(sẵn sàng chạy Kaggle T4 58m)* | *(đã pass smoke WSL GTX 1650)* | Hard-First (`9,5m Easy + 48,5m Hard`), exact VFlip equivariance, `dead=-0,45`, `mix=0,50`, exact `argmin-HP + killshot`, combat-gated green zone, Adaptive Heuristic PFSP |
