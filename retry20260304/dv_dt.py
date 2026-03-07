import numpy as np
import matplotlib.pyplot as plt

def compute_dvdt(t, V):
    dt = t[1] - t[0]
    dVdt = np.gradient(V, dt)
    return dVdt

def plot_dvdt_compare(t_cci, V_cci, t_naive, V_naive):
    dVdt_cci = compute_dvdt(t_cci, V_cci)
    dVdt_naive = compute_dvdt(t_naive, V_naive)

    plt.figure(figsize=(10,6))
    plt.plot(t_cci, dVdt_cci, label="CCI dV/dt", linewidth=2)
    plt.plot(t_naive, dVdt_naive, label="Naive dV/dt", linewidth=2)

    plt.xlabel("Time (ms)")
    plt.ylabel("dV/dt (mV/ms)")
    plt.title("CCI vs Naive 的 dV/dt 对比")
    plt.legend()
    plt.grid(True)
    plt.show()

    return dVdt_cci, dVdt_naive

cci = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
naive = np.load("PVIN_naive_step.npy", allow_pickle=True).item()

t_cci = cci[200]["t"]
V_cci = cci[200]["V"]

t_naive = naive[200]["t"]
V_naive = naive[200]["V"]

dVdt_cci, dVdt_naive = plot_dvdt_compare(t_cci, V_cci, t_naive, V_naive)
