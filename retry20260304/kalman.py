from PINV import runHHmodel_STEP_py
import matplotlib.pyplot as plt
import numpy as np

# 1. 生成理想波形（真值）
t, V_clean, I = runHHmodel_STEP_py(Bt=90,gSK=10,ksk=0.8, Iapp_test=200, dt=0.001, plot=False)

# 2. 加噪声（观测信号）
sigma = 0.5  # 噪声强度（mV）
V_noisy = V_clean + np.random.normal(0, sigma, size=V_clean.shape)
plt.figure(4)
plt.plot(t,V_noisy)
plt.show()

def kalman_filter_1d(z, Q=1e-4, R=0.5**2):
    """
    z: 观测序列（V_noisy）
    Q: 过程噪声方差
    R: 观测噪声方差
    返回：滤波后的估计 x_hat
    """
    n = len(z)
    x_hat = np.zeros(n)
    P = 1.0  # 初始协方差
    x = z[0] # 初始状态估计

    for k in range(n):
        # 预测
        x_pred = x
        P_pred = P + Q

        # 更新
        K = P_pred / (P_pred + R)
        x = x_pred + K * (z[k] - x_pred)
        P = (1 - K) * P_pred

        x_hat[k] = x

    return x_hat

V_kalman = kalman_filter_1d(V_noisy)

plt.figure(figsize=(8,4))
plt.plot(t, V_clean, 'k', label='clean')
plt.plot(t, V_noisy, 'r', alpha=0.3, label='noisy')
plt.plot(t, V_kalman, 'b', label='kalman')
plt.xlabel("Time (ms)")
plt.ylabel("V (mV)")
plt.legend()
plt.show()