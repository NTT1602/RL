# === STUDENT-EDITABLE CONFIGURATION ===
SMOKE_TEST = False           # first test: True (short), real baseline: False
# Hard được chấm nặng hơn nên dồn thời gian cho Hard. Bước nhảy pha cần ~100 vòng PPO (entropy < 1):
# trên CPU ~21 s/vòng -> ~35-40 phút; GPU nhanh hơn -> còn thời gian cho giai đoạn gặp heuristic.
EASY_MINUTES = 15.0
HARD_MINUTES = 40.0
assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'
TRAINING_LIMIT_SECONDS = 60 * 60

# v3 - tăng tốc: thu thập dữ liệu (CPU) song song với cập nhật mạng (GPU). False = tuần tự như v2.
ASYNC_COLLECT = True
# v3 - đo tốc độ: TRƯỚC khi train, chạy thử 25 vòng Hard ở chế độ tuần tự rồi 25 vòng song song và in bảng
# thời gian. Mất ~3-5 phút, KHÔNG tính vào ngân sách 60 phút và KHÔNG ảnh hưởng policy (bỏ đi sau khi đo).
# Lần chạy nộp bài chính thức: đặt False.
SPEED_BENCH = True
SPEED_BENCH_ITERS = 25

TRAIN_SEEDS = {'easy': 123, 'hard': 456}
# Đối thủ lúc train: Random cho đến bước nhảy pha, sau đó Random + heuristic aggressive của nhóm.
# Base policy KHÔNG dùng để train / chọn checkpoint.
TRAIN_OPPONENT_MODE = 'random_then_mixed'
MIXED_NOISES = (0.5, 0.2)    # aggr@0.5, aggr@0.2
BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH','')

# Base policy chỉ dùng ở cell đánh giá (Performance Evaluation).
if not BASE_POLICY_PATH and Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').exists():
    found = list(Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').rglob('base_policy_hard.pt'))
    if found:
        BASE_POLICY_PATH = str(found[0])

base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file() else None
print('Staff base policy:',BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')

# WALL-CLOCK BUDGET: only the train functions count, NOT the evaluation cells.
train_seconds_used = 0.0

def allowed_training_seconds(requested_minutes):
    left = TRAINING_LIMIT_SECONDS - train_seconds_used
    if left <= 0: raise RuntimeError('60-minute combined training budget exhausted')
    return min(requested_minutes*60, left)
