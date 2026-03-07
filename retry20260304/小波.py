import numpy as np
import matplotlib.pyplot as plt
import pywt

def plot_wavelet_features(t, V, axs, wavelet='mexh', scales=np.arange(1, 128)):
    coefficients, frequencies = pywt.cwt(V, scales, wavelet, sampling_period=t[1]-t[0])
    power = (coefficients ** 2)

    HF = power[1:10].sum(axis=0)
    MF = power[10:30].sum(axis=0)
    LF = power[30:80].sum(axis=0)

    # 原始波形
    axs[0].plot(t, V)
    axs[0].set_ylabel("V (mV)")

    # 小波时频图
    im = axs[1].imshow(power, extent=[t[0], t[-1], scales[-1], scales[0]],
                       cmap='jet', aspect='auto')
    axs[1].set_ylabel("Scale")
    plt.colorbar(im, ax=axs[1])

    # 高频能量
    axs[2].plot(t[:len(HF)], HF)
    axs[2].set_ylabel("HF Energy")

    # 中频/低频能量
    axs[3].plot(t[:len(MF)], MF, label="MF")
    axs[3].plot(t[:len(LF)], LF, label="LF")
    axs[3].set_ylabel("Energy")
    axs[3].legend()

    return HF, MF, LF, power


# ============================
# 加载数据
# ============================
dataset1 = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
dataset2 = np.load("PVIN_naive_step.npy", allow_pickle=True).item()

t1 = dataset1[150]["t"]
V1 = dataset1[150]["V"]

t2 = dataset2[150]["t"]
V2 = dataset2[150]["V"]

# ============================
# 画 CCI 小波图
# ============================
fig, axs = plt.subplots(4, 1, figsize=(10, 12))
fig.suptitle("CCI Wavelet Transform", fontsize=16)
plot_wavelet_features(t1, V1, axs)
plt.tight_layout()

# ============================
# 画 Naive 小波图
# ============================
fig, axs = plt.subplots(4, 1, figsize=(10, 12))
fig.suptitle("Naive Wavelet Transform", fontsize=16)
plot_wavelet_features(t2, V2, axs)
plt.tight_layout()
plt.show()
