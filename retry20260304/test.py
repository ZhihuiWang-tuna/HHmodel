import matplotlib.pyplot as plt
import PINV
import numpy as np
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



Bt_list = [1, 5, 10, 30, 90, 200]
colors = ['red', 'orange', 'gold', 'green', 'blue', 'purple']

plt.figure(figsize=(10, 6))
first_params ={'Bt': np.float64(23.921266635364148), 'gSK': np.float64(5.771144345078408), 'ksk': np.float64(0.6764004304455367)}
best_params = {'Bt': np.float64(48.15648388086558), 'gSK': np.float64(11.989123678768394), 'ksk': np.float64(0.6906760672085073)}
Iapp = 200
true_Bt, true_gSK, true_ksk = 90, 10, 0.8
dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
t_data, V_data = dataset[Iapp]["t"], dataset[Iapp]["V"]

t_fit, V_fit, _ = PINV.runHHmodel_STEP_py(
    Bt=best_params["Bt"],
    gSK=best_params["gSK"],
    ksk=best_params["ksk"],
    Iapp_test=Iapp,
    dt=0.01,
    plot=False
)
t_fit1, V_fit1, _ = PINV.runHHmodel_STEP_py(
    Bt=first_params["Bt"],
    gSK=first_params["gSK"],
    ksk=first_params["ksk"],
    Iapp_test=Iapp,
    dt=0.01,
    plot=False
)


plt.figure()
plt.plot(t_data, V_data, 'k', label='data (true)')
plt.plot(t_fit1, V_fit1, 'r--', label='fit (GA)')
#plt.plot(t_fit1, V_fit1, 'g--', label='fit1 (GA)')
plt.legend()

fig, axs = plt.subplots(4, 1, figsize=(10, 12))
fig.suptitle("CCI Wavelet Transform", fontsize=16)
plot_wavelet_features(t_fit1, V_fit1, axs)
plt.tight_layout()
plt.show()