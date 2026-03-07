import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PVIN 模型（NumPy 版，用于生成数据集）
# ============================================================
class PVIN_HH_Ma_numpy:
    def __init__(self, Bt, gSK, ksk, Iapp, dt=0.01, T=400.0):
        self.Bt = Bt
        self.gSK = gSK
        self.ksk = ksk
        self.Iapp = Iapp
        self.dt = dt
        self.T = T

        # 固定参数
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

        self.Vm = -17.5
        self.Sm = -11.4
        self.Aah = 0.0025
        self.Sah = 10.0
        self.Vah = 23.0
        self.Abh = 0.094
        self.Sbh = -5.5
        self.Vbh = -31.0

        self.Aan1 = 0.002
        self.Van1 = -30.0
        self.San1 = -9.0
        self.Abn1 = 0.017
        self.Vbn1 = -35.0
        self.Sbn1 = 5.9

        self.Aan3 = 1.98
        self.Van3 = 96.0
        self.San3 = -12.6
        self.Abn3 = 0.34
        self.Vbn3 = -36.0
        self.Sbn3 = 10.5

        self.Va = 3.0
        self.Sa = -10.4

        self.nk = 5
        self.F = 0.0964853321
        self.mArea = 3000.0
        self.d = 0.1
        self.Car = 0.07
        self.KD = 0.1

        # 初始条件
        self.V = -69.9853123603117
        self.h = 0.999439610028142
        self.n1 = 0.000453598845522021
        self.n3 = 0.000112234556488220
        self.Cai = 0.0295977873620370

    # ------------------------------------------------------------
    # 单步 Euler
    # ------------------------------------------------------------
    def step(self, Iapp):
        V, h, n1, n3, Cai = self.V, self.h, self.n1, self.n3, self.Cai

        # INa
        mmax = 1.0 / (1.0 + np.exp((V - self.Vm) / self.Sm))
        ah = self.Aah / np.exp((V - self.Vah) / self.Sah)
        bh = self.Abh * (V - self.Vbh) / (1.0 - np.exp((V - self.Vbh) / self.Sbh))
        INa = self.gNa * (mmax ** 3) * h * (V - self.VNa)

        # IKv1
        an1 = self.Aan1 * (V - self.Van1) / (1.0 - np.exp((V - self.Van1) / self.San1))
        bn1 = self.Abn1 / np.exp((V - self.Vbn1) / self.Sbn1)
        IKv1 = self.gKv1 * (n1 ** 4) * (V - self.VK)

        # IKv3
        an3 = self.Aan3 * (V - self.Van3) / (1.0 - np.exp((V - self.Van3) / self.San3))
        bn3 = self.Abn3 / np.exp((V - self.Vbn3) / self.Sbn3)
        IKv3 = self.gKv3 * (n3 ** 2) * (V - self.VK)

        # ICa
        amax = 1.0 / (1.0 + np.exp((V - self.Va) / self.Sa))
        ICa = self.gCa * (amax ** 2) * (V - self.VCa)

        # ISK
        k = (Cai ** self.nk) / (self.ksk ** self.nk + Cai ** self.nk)
        ISK = self.gSK * k * (V - self.VK)

        # Ileak
        Ileak = self.gleak * (V - self.Vleak)

        # dV/dt
        dVdt = (-Ileak - INa - IKv1 - IKv3 - ICa - ISK + Iapp) / self.Cm

        # gating
        dhdt = ah * (1.0 - h) - bh * h
        dn1dt = an1 * (1.0 - n1) - bn1 * n1
        dn3dt = an3 * (1.0 - n3) - bn3 * n3

        # Ca dynamics
        dCaidt = (-ICa / (2.0 * self.F * self.mArea * self.d)
                  - self.pgamma * (Cai - self.Car)) / (1.0 + self.Bt / self.KD)

        # Euler 更新
        self.V += self.dt * dVdt
        self.h += self.dt * dhdt
        self.n1 += self.dt * dn1dt
        self.n3 += self.dt * dn3dt
        self.Cai += self.dt * dCaidt

        # 裁剪
        self.V = np.clip(self.V, -120, 80)

        return self.V, self.Cai, INa, IKv1, IKv3, ICa, ISK, Ileak


# ============================================================
# 2. 数据集生成器
# ============================================================
def generate_step_dataset_full(
        Bt=90,
        currents=None,
        dt=0.01,
        save=True,
        save_name="PVIN_full_step.npy",
        plot_example=True
    ):

    if currents is None:
        currents = [-200, -150, -50, 0, 50, 100, 150, 160, 170, 180, 190]

    dataset = {}

    for Iapp in currents:
        print(f"Running Bt={Bt}, Iapp={Iapp} pA ...")

        model = PVIN_HH_Ma_numpy(Bt=Bt, gSK=10, ksk=0.8, Iapp=Iapp, dt=dt)

        steps = int(400 / dt)
        t = np.arange(steps) * dt

        V_list = []
        Cai_list = []
        INa_list = []
        IKv1_list = []
        IKv3_list = []
        ICa_list = []
        ISK_list = []
        Ileak_list = []
        I_list = []

        for ti in t:
            # step 协议
            if ti < 50:
                Iinj = -100
            elif ti < 350:
                Iinj = -100 + Iapp
            else:
                Iinj = -100

            V, Cai, INa, IKv1, IKv3, ICa, ISK, Ileak = model.step(Iinj)

            V_list.append(V)
            Cai_list.append(Cai)
            INa_list.append(INa)
            IKv1_list.append(IKv1)
            IKv3_list.append(IKv3)
            ICa_list.append(ICa)
            ISK_list.append(ISK)
            Ileak_list.append(Ileak)
            I_list.append(Iinj)

        dataset[Iapp] = {
            "t": t,
            "V": np.array(V_list),
            "I": np.array(I_list),
            "Cai": np.array(Cai_list),
            "INa": np.array(INa_list),
            "IKv1": np.array(IKv1_list),
            "IKv3": np.array(IKv3_list),
            "ICa": np.array(ICa_list),
            "ISK": np.array(ISK_list),
            "Ileak": np.array(Ileak_list),
        }

    if save:
        np.save(save_name, dataset)
        print(f"Dataset saved to {save_name}")

    if plot_example:
        example_I = currents[len(currents)//2]
        plt.figure(figsize=(8,4))
        plt.plot(dataset[example_I]["t"], dataset[example_I]["V"], 'k')
        plt.title(f"Example: Bt={Bt}, I={example_I} pA")
        plt.xlabel("Time (ms)")
        plt.ylabel("V (mV)")
        plt.tight_layout()
        plt.show()

    return dataset


# ============================================================
# 运行生成器
# ============================================================
dataset_full = generate_step_dataset_full(
    Bt=90,
    currents=[-200, -150, -50, 0, 50, 100, 150, 160, 170, 180, 190],
    dt=0.01,
    save=True,
    save_name="PVIN_naive_step.npy"
)
dataset_full = generate_step_dataset_full(
    Bt=10,
    currents=[-200, -150, -50, 0, 50, 100, 150, 160, 170, 180, 190],
    dt=0.01,
    save=True,
    save_name="PVIN_cci_step.npy"
)
