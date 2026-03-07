import numpy as np
import math
import matplotlib.pyplot as plt

class Gate:
    def __init__(self, inf_func, tau_func, x0):
        self.inf = inf_func
        self.tau = tau_func
        self.x = x0

    def step(self, V, dt):
        dx = (self.inf(V) - self.x) / self.tau(V)
        self.x += dt * dx
        return self.x


class Channel:
    def __init__(self, gbar, E, gates=None, extra_inf=None):
        self.gbar = gbar
        self.E = E
        self.gates = gates if gates is not None else {}
        self.extra_inf = extra_inf

    def conductance(self, V):
        g = self.gbar
        for name, (gate, power) in self.gates.items():
            g *= gate.x ** power
        if self.extra_inf is not None:
            g *= self.extra_inf(V)
        return g

    def current(self, V):
        return self.conductance(V) * (V - self.E)


class PVIN_HH:
    """
    修正后的 Ma 2023 PVIN 模型（Python）
    单位全部校准，能稳定产生 +20~+30 mV 的 AP
    """
    def __init__(self, dt=0.01, T=1500, I_step=200, g_scale=None):
        self.dt = dt
        self.T = T
        self.t = np.arange(0, T, dt)
        self.I_step = I_step
        # ---------------- 膜电容（你缺的就是这一行） ----------------
        self.Cm = 30.0 # pF

        # ---------------- 修正后的最大电导（缩小 100 倍） ----------------
        self.gNa = 3.0
        self.gKv1 = 0.15
        self.gKv3 = 1.8
        self.gCa = 0.08
        self.gSK = 0.10
        self.gleak = 0.08

        if g_scale is not None:
            self.gNa *= g_scale.get("Na", 1.0)
            self.gKv1 *= g_scale.get("Kv1", 1.0)
            self.gKv3 *= g_scale.get("Kv3", 1.0)
            self.gCa *= g_scale.get("Ca", 1.0)
            self.gSK *= g_scale.get("SK", 1.0)
            self.gleak *= g_scale.get("leak", 1.0)

        # ---------------- 反转电位 ----------------
        self.ENa = 58.0
        self.EK = -80.0
        self.ECa = 68.0
        self.Eleak = -50.0

        # ---------------- Ca2+ 动力学 ----------------
        self.gamma = 0.01
        self.Ca_rest = 0.07
        self.KSK = 0.8

        # ---------------- 状态变量 ----------------
        self._setup_state()
        self._build_gates_and_channels()

    def _setup_state(self):
        n = len(self.t)
        self.V = np.zeros(n)
        self.V[0] = -60.0

        self.Ca = np.zeros(n)
        self.Ca[0] = self.Ca_rest

        self.INa = np.zeros(n)
        self.IKv1 = np.zeros(n)
        self.IKv3 = np.zeros(n)
        self.ICa = np.zeros(n)
        self.ISK = np.zeros(n)
        self.Ileak = np.zeros(n)

    # ---------------- 构建门控和通道 ----------------
    def _build_gates_and_channels(self):

        # ===== Na =====
        def mNa_inf(V):
            return 1.0 / (1.0 + np.exp((V + 17.5) / -11.4))

        def hNa_inf(V):
            a = (V - 23.0) / (0.0025 * (1 - np.exp(-(V - 23.0) / 10)))
            b = 0.094 * (V + 31.0) / (1 - np.exp(-(V + 31.0) / 5.5))
            return a / (a + b + 1e-6)

        def tau_hNa(V):
            a = (V - 23.0) / (0.0025 * (1 - np.exp(-(V - 23.0) / 10)))
            b = 0.094 * (V + 31.0) / (1 - np.exp(-(V + 31.0) / 5.5))
            return 1.0 / (a + b + 1e-6)

        self.hNa_gate = Gate(hNa_inf, tau_hNa, x0=0.9)

        self.Na_channel = Channel(
            gbar=self.gNa,
            E=self.ENa,
            gates={'hNa': (self.hNa_gate, 1)},
            extra_inf=lambda V: mNa_inf(V) ** 3
        )

        # ===== Kv1.3 =====
        def n1_inf(V):
            a = 0.002 * (V + 30) / (1 - np.exp(-(V + 30) / 9))
            b = 0.017 * np.exp(-(V + 35) / 5.9)
            return a / (a + b + 1e-6)

        def tau_n1(V):
            a = 0.002 * (V + 30) / (1 - np.exp(-(V + 30) / 9))
            b = 0.017 * np.exp(-(V + 35) / 5.9)
            return 1.0 / (a + b + 1e-6)

        self.n1_gate = Gate(n1_inf, tau_n1, x0=0.0)

        self.Kv1_channel = Channel(
            gbar=self.gKv1,
            E=self.EK,
            gates={'n1': (self.n1_gate, 4)}
        )

        # ===== Kv3.1 =====
        def n3_inf(V):
            a = 1.98 * (V - 96) / (1 - np.exp(-(V - 96) / 12.6))
            b = 0.34 * np.exp(-(V + 36) / 10.5)
            return a / (a + b + 1e-6)

        def tau_n3(V):
            a = 1.98 * (V - 96) / (1 - np.exp(-(V - 96) / 12.6))
            b = 0.34 * np.exp(-(V + 36) / 10.5)
            return 1.0 / (a + b + 1e-6)

        self.n3_gate = Gate(n3_inf, tau_n3, x0=0.0)

        self.Kv3_channel = Channel(
            gbar=self.gKv3,
            E=self.EK,
            gates={'n3': (self.n3_gate, 1)}
        )

        # ===== Ca =====
        def mCa_inf(V):
            return 1.0 / (1.0 + np.exp((V - 3) / -10.4))

        self.Ca_channel = Channel(
            gbar=self.gCa,
            E=self.ECa,
            extra_inf=lambda V: mCa_inf(V)
        )

        # ===== SK =====
        def SK_inf(Ca):
            return (Ca ** 4) / (self.KSK ** 4 + Ca ** 4 + 1e-9)

        self.SK_inf = SK_inf

        # ===== Leak =====
        self.Leak_channel = Channel(
            gbar=self.gleak,
            E=self.Eleak
        )

    # ---------------- 单步更新 ----------------
    def _step(self, i, Iapp):
        V = self.V[i]
        Ca = self.Ca[i]

        self.hNa_gate.step(V, self.dt)
        self.n1_gate.step(V, self.dt)
        self.n3_gate.step(V, self.dt)

        self.INa[i] = self.Na_channel.current(V)
        self.IKv1[i] = self.Kv1_channel.current(V)
        self.IKv3[i] = self.Kv3_channel.current(V)
        self.ICa[i] = self.Ca_channel.current(V)

        gSK_eff = self.gSK * self.SK_inf(Ca)
        self.ISK[i] = gSK_eff * (V - self.EK)

        self.Ileak[i] = self.Leak_channel.current(V)

        I_total = self.INa[i] + self.IKv1[i] + self.IKv3[i] + self.ICa[i] + self.ISK[i] + self.Ileak[i]
        dV = (-I_total + Iapp) / self.Cm
        self.V[i+1] = self.V[i] + self.dt * dV

        dCa = -1e-5 * self.ICa[i] - self.gamma * (Ca - self.Ca_rest)
        self.Ca[i+1] = self.Ca[i] + self.dt * dCa

    # ---------------- 运行 step protocol ----------------
    def run(self, I_amp=None, t_on=200, t_off=1200, plot=True):
        if I_amp is None:
            I_amp = self.I_step

        for i in range(len(self.t) - 1):
            t_now = self.t[i]
            Iapp = I_amp if (t_now >= t_on and t_now < t_off) else 0.0
            self._step(i, Iapp)

        if plot:
            plt.plot(self.t, self.V)
            plt.xlabel("Time (ms)")
            plt.ylabel("V (mV)")
            plt.title(f"PVIN HH model (fixed), I={I_amp} pA")
            plt.show()

        return self.V, self.Ca

# 使用示例：
if __name__ == "__main__":
    model = PVIN_HH()
    V, Ca = model.run(I_amp=200.0)

