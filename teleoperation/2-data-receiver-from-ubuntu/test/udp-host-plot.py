import json
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


# --- Configuration ---
LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 57500
LOG_DIR = Path(__file__).resolve().parent / "log"
VALUE_COUNT = 24
ROWS, COLS = 3, 8
HISTORY_SECONDS = 10.0
MAX_SAMPLES = 2000
UPDATE_INTERVAL_MS = 50


buffer_lock = threading.Lock()
times_buffer: deque = deque(maxlen=MAX_SAMPLES)
values_buffer: deque = deque(maxlen=MAX_SAMPLES)
start_time = None


def udp_listener(output_file: Path):
    global start_time
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((LISTEN_IP, LISTEN_PORT))
    print(f"Listening for JSON UDP packets on {LISTEN_IP}:{LISTEN_PORT}")
    print(f"Writing logs to {output_file}")

    log_handle = output_file.open("a", encoding="utf-8")

    try:
        while True:
            data, addr = sock.recvfrom(65535)
            try:
                payload = json.loads(data.decode("utf-8"))
            except json.JSONDecodeError:
                continue

            values = payload.get("values")
            if not isinstance(values, list) or len(values) != VALUE_COUNT:
                continue

            log_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            log_handle.flush()

            now = time.monotonic()
            with buffer_lock:
                if start_time is None:
                    start_time = now
                times_buffer.append(now - start_time)
                values_buffer.append(values)
    finally:
        sock.close()
        log_handle.close()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = LOG_DIR / datetime.now().strftime("udp_values_%Y%m%d%H%M%S.jsonl")

    listener = threading.Thread(target=udp_listener, args=(output_file,), daemon=True)
    listener.start()

    fig, axes = plt.subplots(ROWS, COLS, figsize=(16, 6), sharex=True)
    fig.suptitle(f"Real-time UDP values ({ROWS}x{COLS}) — port {LISTEN_PORT}")

    lines = []
    for r in range(ROWS):
        for c in range(COLS):
            ax = axes[r, c]
            (line,) = ax.plot([], [], lw=1)
            ax.set_title(f"[{r},{c}]  idx={r * COLS + c}", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
            lines.append(line)

    def update(_frame):
        with buffer_lock:
            if not times_buffer:
                return lines
            t = np.fromiter(times_buffer, dtype=float)
            v = np.array(values_buffer, dtype=float)

        for i, line in enumerate(lines):
            line.set_data(t, v[:, i])

        t_max = t[-1]
        t_min = max(0.0, t_max - HISTORY_SECONDS)
        for ax in axes.flat:
            ax.set_xlim(t_min, t_max if t_max > t_min else t_min + 1.0)
            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        return lines

    _anim = FuncAnimation(fig, update, interval=UPDATE_INTERVAL_MS, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
