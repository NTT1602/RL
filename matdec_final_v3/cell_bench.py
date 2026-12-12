# === ĐO TỐC ĐỘ (v3, tuỳ chọn) - không tính vào ngân sách, policy ở đây bị bỏ đi ===
# So sánh thời gian mỗi vòng: tuần tự (như v2) và song song (thu thập || cập nhật). Chỉ chạy khi SPEED_BENCH.
# Đọc kết quả: "chờ dữ liệu" gần 0 ở chế độ song song = env đã kịp chạy xong trong lúc GPU cập nhật.
if SPEED_BENCH and not SMOKE_TEST:
    bench = {}
    for mode in (False, True):
        cfg_b = dict(MATDEC_CFG, async_collect=mode, print_every=10**9)
        _, h_b, _ = train_one_setting('hard', TRAIN_SEEDS['hard'] + 777, 10**9, cfg=cfg_b, max_iters=SPEED_BENCH_ITERS)
        bench['song song' if mode else 'tuần tự'] = float(np.mean([a['iter_sec'] for a in h_b[3:]]))
    print('\n=== KẾT QUẢ ĐO TỐC ĐỘ (Hard, đối thủ Random, s/vòng) ===')
    for k, v in bench.items():
        print(f'{k:10s} {v:.2f} s/vòng -> {HARD_MINUTES * 60 / v:.0f} vòng trong {HARD_MINUTES:.0f} phút Hard')
    print(f"tăng tốc: x{bench['tuần tự'] / bench['song song']:.2f} | CPU: {os.cpu_count()} nhân | GPU: "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không có'}")
    del h_b
