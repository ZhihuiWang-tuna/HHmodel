import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import get_window
from numpy.fft import rfft, rfftfreq


# -----------------------------
# 1. Spike detection
# -----------------------------
def detect_spikes(V, threshold=-20):
    V = np.asarray(V)
    peaks = np.where(
        (V[1:-1] > threshold) &
        (V[1:-1] > V[:-2]) &
        (V[1:-1] > V[2:])
    )[0]
    return peaks


# -----------------------------
# 2. Threshold-based AP slicing
# -----------------------------
def ap_window_threshold(V, pk, threshold=-20):
    N = len(V)

    # 左侧：下降到阈值以下
    i = pk
    while i > 0 and V[i] > threshold:
        i -= 1
    left = i

    # 右侧：再次下降到阈值以下
    j = pk
    while j < N-1 and V[j] > threshold:
        j += 1
    right = j

    # 防止窗口太小
    if right - left < 5:
        left = max(0, pk - 20)
        right = min(N-1, pk + 20)

    return left, right


# -----------------------------
# 3. FFT of a single AP segment
# -----------------------------
def ap_fft(seg_v, dt):
    w = get_window("hann", len(seg_v))
    x = seg_v * w
    F = np.abs(rfft(x))
    freqs = rfftfreq(len(x), dt)
    return freqs, F


# -----------------------------
# 4. Main visualization function
# -----------------------------
def visualize_ap_fft_threshold(t, V, threshold=-20):
    dt = t[1] - t[0]
    spikes = detect_spikes(V, threshold)

    print(f"Detected spikes: {len(spikes)}")

    # -----------------------------
    # (A) 原始波形 + 切片位置
    # -----------------------------
    plt.figure(figsize=(12, 4))
    plt.plot(t, V, 'k')
    plt.title("原始波形 + 阈值切片 AP 区间")

    ap_segments = []
    for pk in spikes:
        l, r = ap_window_threshold(V, pk, threshold)
        plt.axvspan(t[l], t[r], color='red', alpha=0.2)
        ap_segments.append((l, r))

    plt.tight_layout()
    plt.show()

    # -----------------------------
    # (B) 每个 AP 的 FFT（自动排版）
    # -----------------------------
    n = len(ap_segments)
    cols = 4
    rows = int(np.ceil(n / cols))

    fig, axs = plt.subplots(rows, cols, figsize=(16, 3*rows))
    axs = axs.flatten()

    for i, (l, r) in enumerate(ap_segments):
        seg_v = V[l:r+1]
        freqs, F = ap_fft(seg_v, dt)

        axs[i].plot(freqs, F)
        axs[i].set_title(f"Spike {i+1}")
        axs[i].set_xlim(0, 1000)

    # 隐藏多余子图
    for j in range(i+1, len(axs)):
        axs[j].axis("off")

    fig.suptitle("每个动作电位的 FFT（阈值切片，自适应 spike 数量）", fontsize=16)
    plt.tight_layout()
    plt.show()

Iapp = 200
true_Bt, true_gSK, true_ksk = 90, 10, 0.8
dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
t_data, V_data = dataset[Iapp]["t"], dataset[Iapp]["V"]

visualize_ap_fft_threshold(t_data,V_data)