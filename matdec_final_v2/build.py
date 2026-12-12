"""Build MatDec_final.ipynb (v2, 60-minute version) from the v1 backup + the cell_*.py files here.
Also writes smoke.py (all code cells except the pip-install cell) for a Docker smoke test."""
import json, copy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "MatDec_final_v1_backup.ipynb")
DST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "MatDec_final.ipynb")

INTRO = """## MAT-Dec: tóm tắt (bản 60 phút)

Bản mạnh nhất đã đo được trong ngân sách 60 phút: **MAPPO actor + Transformer critic + combo1**. Đấu **Random cho đến bước nhảy pha, sau đó thêm heuristic aggressive của nhóm**, và **giữ checkpoint tốt nhất**.

| Thành phần | Cell | Vì sao (số đo trên CPU, thang = TB S_B gặp Random, aggr@0.5, aggr@0.2, aggr@0.1) |
|---|---|---|
| Action mask trong actor | Network | Bỏ hành động vô nghĩa. Thang 0.024 → 0.751. |
| 8 env song song (process riêng) | Parallel envs | Nhiều dữ liệu hơn trong cùng thời gian. |
| Actor nhỏ (CNN 32 kênh, 128 ẩn) | Network | Actor gấp đôi chậm gấp đôi/vòng → ở phút 60 tệ hơn (0.79 so với 0.91). |
| Transformer critic (1 token / quân) | Network | Critic thấy cả đội. Thang 0.751 → 0.816. Chỉ dùng lúc train. |
| Minibatch = env-step nguyên vẹn, actor học 25% quân | Train | Critic cần mọi token; 81 quân chung policy nên 25% là đủ. |
| combo1: `team_mix 0.5`, `time_coef 0.005`, `critic_every 4` | Train | Reward nửa cá nhân nửa đội; không câu giờ; nhiều vòng PPO hơn. |
| **Mở heuristic khi entropy < 1** | Heuristic + Train | Gặp aggr *trước* bước nhảy pha: −0.09. *Sau* bước nhảy: aggr@0.1 0.75 → 0.93, thang 0.91 → 0.96. Mở theo entropy chứ không theo phút, vì tốc độ Kaggle khác máy đo. |
| **Giữ checkpoint tốt nhất** (chấm trên ván gặp heuristic lúc train) | Train | Bản cuối có thể tụt (1 run: 0.92 → 0.61). |

Đã thử nhưng **không** đưa vào, vì hại hoặc không giúp trong 60 phút:
- bắt chước heuristic trước (BC/DAgger, kickstarting);
- gặp heuristic mạnh (commander/crescent/lanchester) từ đầu, vì ở phút 60 vẫn thua gần hết;
- self-play;
- rollout 32 bước;
- entropy 0.003.

Base policy **chỉ** dùng ở cell đánh giá. Không dùng `EVAL_SEED` ở đâu khác.

**Đọc log:**
- Dòng `-> thêm đối thủ` cho biết bước nhảy pha xảy ra ở vòng/phút nào.
- Nếu Hard không bao giờ in dòng này, là chưa đủ vòng PPO. Xem `s/it`: trên GPU nên ≤ 12 s/vòng.
"""


def code(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(True))


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.splitlines(True))


def read(name):
    return open(os.path.join(HERE, name), encoding="utf-8").read().rstrip("\n")


nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]
text = lambda c: "".join(c["source"])
assert text(cells[1]).startswith("## MAT-Dec") and text(cells[10]).startswith("# === STUDENT-EDITABLE")
assert text(cells[12]).startswith("# === K MÔI TRƯỜNG") and text(cells[16]).startswith("MATDEC_CFG")
assert text(cells[24]).startswith("# Learning diagnostics")
cells[1] = md(INTRO)
cells[10] = code(read("cell_config.py"))
cells[12] = code(read("cell_parallel.py"))
cells[16] = code(read("cell_train.py"))
cells[24] = code(read("cell_diag.py"))
# new cell after the network (needs C, MOVE, ATT, STAY, Policy, RandomPolicy)
cells[15:15] = [md("## 5b. Heuristic opponents (của nhóm, không phải base policy)"), code(read("cell_heuristic.py"))]
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", DST, len(cells), "cells")

# smoke script: every code cell except the pip-install one, up to the TorchScript interface test
smoke = []
for c in cells:
    if c["cell_type"] != "code" or "pip','install" in text(c):
        continue
    smoke.append(text(c))
    if "PASS TorchScript interface" in text(c):
        break
open(os.path.join(HERE, "smoke.py"), "w", encoding="utf-8").write("import os\nfrom pathlib import Path\n\n" + "\n\n".join(smoke))
print("wrote smoke.py")
