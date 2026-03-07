import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

class PVIN_HH_Ma:
    """
    直接按 Ma 等人 PVIN_HH.m 翻译的 Python 版
    y = [V, h, n1, n3, Cai]
    r = [Bt, gSK, ksk, Iapp]
    这里只实现 mytype='step'
    """
    def __init__(self, Bt=90.0, gSK=10.0, ksk=0.8, Iapp=200.0,
                 dt=0.001, T=1500.0):
        self.dt = dt
        self.T = T   #运行时间
        self.t = np.arange(0, T+dt, dt)

        # 参数 r: [Bt, gSK, ksk, Iapp]
        self.Bt = Bt
        self.gSK = gSK
        self.ksk = ksk
        self.Iapp = Iapp

        # ---- Model parameters (完全照抄 MATLAB) ----
        self.gNa = 300.0
        self.VNa = 58.0
        self.gKv1 = 15.0
        self.gKv3 = 180.0
        self.VK = -80.0
        self.gCa = 8.0
        self.VCa = 68.0
        self.Vleak = -50.0
        self.gleak = 8.0
        self.Cm = 30.0
        self.pgamma = 0.01

        # INa gating
        self.Vm = -17.5
        self.Sm = -11.4
        self.Aah = 0.0025
        self.Sah = 10.0
        self.Vah = 23.0
        self.Abh = 0.094
        self.Sbh = -5.5
        self.Vbh = -31.0

        # IKv1
        self.Aan1 = 0.002
        self.Van1 = -30.0
        self.San1 = -9.0
        self.Abn1 = 0.017
        self.Vbn1 = -35.0
        self.Sbn1 = 5.9

        # IKv3
        self.Aan3 = 1.98
        self.Van3 = 96.0
        self.San3 = -12.6
        self.Abn3 = 0.34
        self.Vbn3 = -36.0
        self.Sbn3 = 10.5

        # ICa
        self.Va = 3.0
        self.Sa = -10.4

        # ISK
        self.nk = 5
        # ksk 用 self.ksk

        # Ca dynamics
        self.F = 0.0964853321
        self.mArea = 3000.0
        self.d = 0.1
        self.Car = 0.07
        self.KD = 0.1

        # ---- 状态变量 ----
        n = len(self.t)
        self.V = np.zeros(n)
        self.h = np.zeros(n)
        self.n1 = np.zeros(n)
        self.n3 = np.zeros(n)
        self.Cai = np.zeros(n)
        self.INa=np.zeros(n)
        self.IKv1 = np.zeros(n)
        self.IKv3 = np.zeros(n)
        self.ICai = np.zeros(n)
        self.ISK = np.zeros(n)
        self.Ileak = np.zeros(n)
        self.INa_last=0
        self.IKv1_last=0
        self.IKv3_last=0
        self.ICai_last=0
        self.ISK_last=0
        self.Ileak_last=0
        # 初始条件（你可以用 MATLAB 里的 y0 替换）
        self.V[0] = -69.9853123603117
        self.h[0] = 0.999439610028142
        self.n1[0] = 0.000453598845522021
        self.n3[0] = 0.000112234556488220
        self.Cai[0] =0.0295977873620370

    def _derivatives(self, t, y):
        """
        y = [V, h, n1, n3, Cai]
        返回 dydt（完全照 MATLAB 的 dydt 写）
        """
        V, h, n1, n3, Cai = y

        # ---- INa ----
        mmax = 1.0 / (1.0 + np.exp((V - self.Vm) / self.Sm))
        ah = self.Aah / np.exp((V - self.Vah) / self.Sah)
        bh = self.Abh * (V - self.Vbh) / (1.0 - np.exp((V - self.Vbh) / self.Sbh))
        self.INa_last = self.gNa * (mmax ** 3) * h * (V - self.VNa)

        # ---- IKv1 ----
        an1 = self.Aan1 * (V - self.Van1) / (1.0 - np.exp((V - self.Van1) / self.San1))
        bn1 = self.Abn1 / np.exp((V - self.Vbn1) / self.Sbn1)
        self.IKv1_last = self.gKv1 * (n1 ** 4) * (V - self.VK)

        # ---- IKv3 ----
        an3 = self.Aan3 * (V - self.Van3) / (1.0 - np.exp((V - self.Van3) / self.San3))
        bn3 = self.Abn3 / np.exp((V - self.Vbn3) / self.Sbn3)
        self.IKv3_last = self.gKv3 * (n3 ** 2) * (V - self.VK)


        # ---- ICa ----
        amax = 1.0 / (1.0 + np.exp((V - self.Va) / self.Sa))
        self.ICai_last = self.gCa * (amax ** 2) * (V - self.VCa)

        # ---- ISK ----
        k = (Cai ** self.nk) / (self.ksk ** self.nk + Cai ** self.nk)
        self.ISK_last = self.gSK * k * (V - self.VK)

        # ---- Ileak ----
        self.Ileak_last = self.gleak * (V - self.Vleak)

        # ---- Iapp（step）----
        Iapp = self.Iapp

        # ---- ODEs ----
        dVdt = (-self.Ileak_last - self.INa_last - self.IKv1_last - self.IKv3_last - self.ICai_last - self.ISK_last + Iapp) / self.Cm
        dhdt = ah * (1.0 - h) - bh * h
        dn1dt = an1 * (1.0 - n1) - bn1 * n1
        dn3dt = an3 * (1.0 - n3) - bn3 * n3
        dCaidt = (-self.ICai_last / (2.0 * self.F * self.mArea * self.d) - self.pgamma * (Cai - self.Car)) / (1.0 + self.Bt / self.KD)

        return np.array([dVdt, dhdt, dn1dt, dn3dt, dCaidt])

    def run_step(self, plot=True):
        """
        用显式 Euler 积分近似 ODE45
        """
        for i in range(len(self.t) - 1):
            y = np.array([self.V[i], self.h[i], self.n1[i], self.n3[i], self.Cai[i]])
            dydt = self._derivatives(self.t[i], y)
            self.INa[i]=self.INa_last
            self.IKv1[i]=self.IKv1_last
            self.IKv3[i]=self.IKv3_last
            self.ICai[i]=self.ICai_last
            self.ISK[i]=self.ISK_last
            self.Ileak[i]=self.Ileak_last
            y_next = y + self.dt * dydt
            self.V[i+1], self.h[i+1], self.n1[i+1], self.n3[i+1], self.Cai[i+1] = y_next

        if plot:
            plt.figure(figsize=(8,4))
            plt.plot(self.t, self.V)
            plt.xlabel("Time (ms)")
            plt.ylabel("V (mV)")
            plt.title(f"PVIN_HH_Ma step, I = {self.Iapp} pA")
            plt.tight_layout()
            plt.show()

        return self.t, self.V, self.Cai


def runHHmodel_STEP_py(Bt, gSK, ksk, Iapp_test, dt=0.001, plot=True):
    """
    完全替代 solve_ivp 的 Euler 版本
    速度提升 20~50 倍，适合 GA
    """

    # ---- Step 协议参数 ----
    holdI = -100.0
    interval = [50.0, 300.0, 50.0]  # ms
    T_total = sum(interval)

    # ---- 构造模型 ----
    model = PVIN_HH_Ma(
        Bt=Bt,
        gSK=gSK,
        ksk=ksk,
        Iapp=holdI,   # 初始为 holding 电流
        dt=dt,
        T=T_total
    )

    # ---- 初始条件（与 MATLAB 一致）----
    y = np.array([
        -69.9853123603117,
        0.999439610028142,
        0.000453598845522021,
        0.000112234556488220,
        0.0295977873620370
    ])

    # ---- 输出轨迹 ----
    t_total = model.t
    V_total = np.zeros_like(t_total)
    I_total = np.zeros_like(t_total)

    # ---- Euler 积分 ----
    for i, t in enumerate(t_total):

        # 1) 根据时间段切换电流
        if t < interval[0]:
            model.Iapp = holdI
        elif t < interval[0] + interval[1]:
            model.Iapp = holdI + Iapp_test
        else:
            model.Iapp = holdI

        # 2) 保存电流
        I_total[i] = model.Iapp

        # 3) 保存电压
        V_total[i] = y[0]

        # 4) Euler 更新
        dydt = model._derivatives(t, y)

        # 防止爆炸：限制电压范围
        y_next = y + dt * dydt
        y_next[0] = np.clip(y_next[0], -120, 80)

        y = y_next

    # ---- 绘图 ----
    if plot:
        # plt.figure(figsize=(8,5))
        plt.subplot(2,1,1)
        plt.color_sequences()
        plt.plot(t_total, V_total, 'k')
        plt.ylabel("V (mV)")
        plt.title(f"Euler PVIN Step: Bt={Bt}, gSK={gSK}, ksk={ksk}, I={Iapp_test}")

        plt.subplot(2,1,2)
        plt.plot(t_total, I_total, 'k')
        plt.ylabel("I (pA)")
        plt.xlabel("Time (ms)")
        plt.tight_layout()

    return t_total, V_total, I_total



# def generate_step_dataset(
#         Bt=90,                     # naive=90, CCI=10
#         currents=None,             # 电流列表，例如 [-200,-150,...,200]
#         dt=0.001,
#         save=False,
#         save_name="PVIN_step_dataset.npy",
#         plot_example=True
#     ):
#     """
#     批量生成 Step 数据集（完全对齐 MATLAB 的 runHHmodel_STEP）
#     返回一个 dict:
#         {
#             Iapp: {
#                 "t": 时间数组,
#                 "V": 电压轨迹,
#                 "I": 电流轨迹
#             },
#             ...
#         }
#     """
#
#     if currents is None:
#         currents = list(range(-200, 250, 50))  # 默认 -200 → 200 pA
#
#     dataset = {}
#
#     for Iapp in currents:
#         print(f"Running Bt={Bt}, Iapp={Iapp} pA ...")
#
#         t, V, I = runHHmodel_STEP_py(
#             Bt=Bt,
#             gSK=10,
#             ksk=0.8,
#             Iapp_test=Iapp,
#             dt=dt,
#             plot=False
#         )
#
#         dataset[Iapp] = {
#             "t": t,
#             "V": V,
#             "I": I
#         }
#
#     # 可选：保存
#     if save:
#         np.save(save_name, dataset)
#         print(f"Dataset saved to {save_name}")
#
#     # 可选：画一个示例
#     if plot_example:
#         example_I = currents[len(currents)//2]
#         plt.figure(figsize=(8,4))
#         plt.plot(dataset[example_I]["t"], dataset[example_I]["V"], 'k')
#         plt.title(f"Example: Bt={Bt}, I={example_I} pA")
#         plt.xlabel("Time (ms)")
#         plt.ylabel("V (mV)")
#         plt.tight_layout()
#         plt.show()
#
#     return dataset
#
# dataset_naive = generate_step_dataset(
#     Bt=90,
#     currents=range(-200, 250, 50),
#     dt=0.001,
#     save=True,
#     save_name="PVIN_naive_step.npy"
# )
#
# dataset_cci = generate_step_dataset(
#     Bt=10,
#     currents=range(-200, 250, 50),
#     dt=0.01,
#     save=True,
#     save_name="PVIN_cci_step.npy"
# )

# model = PVIN_HH_Ma(Bt=90.0, Iapp=200.0, dt=0.001, T=1000.0)
# # t, V, Cai = model.run_step()
# t, V, I = runHHmodel_STEP_py(Bt=90, Iapp_test=200)



