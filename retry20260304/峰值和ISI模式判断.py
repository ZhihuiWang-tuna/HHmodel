import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import PINV
jax.config.update("jax_enable_x64", True)


# ============================================================
# 1. HH 模型（JAX）
# ============================================================
@jax.jit
def runHHmodel_STEP_pvin_jax(Bt, gSK, ksk, Iapp_test,
                             dt=0.01,
                             holdI=-100.0,
                             interval=(50.0, 300.0, 50.0)):
    """
    JAX 版 PVIN_HH_Ma step 协议
    完全对应 runHHmodel_STEP_py：
      - y = [V, h, n1, n3, Cai]
      - INa, IKv1, IKv3, ICa, ISK, Ileak
      - Ca dynamics
      - step: 0-50 hold, 50-350 hold+Iapp, 350-400 hold
    """

    # ---- 时间轴 ----
    T_total = interval[0] + interval[1] + interval[2]
    steps = int(T_total / dt) + 1
    t = jnp.arange(steps) * dt

    # ---- 固定参数（照抄 PVIN_HH_Ma.__init__）----
    gNa = 300.0
    VNa = 58.0
    gKv1 = 15.0
    gKv3 = 180.0
    VK = -80.0
    gCa = 8.0
    VCa = 68.0
    Vleak = -50.0
    gleak = 8.0
    Cm = 30.0
    pgamma = 0.01

    Vm = -17.5
    Sm = -11.4
    Aah = 0.0025
    Sah = 10.0
    Vah = 23.0
    Abh = 0.094
    Sbh = -5.5
    Vbh = -31.0

    Aan1 = 0.002
    Van1 = -30.0
    San1 = -9.0
    Abn1 = 0.017
    Vbn1 = -35.0
    Sbn1 = 5.9

    Aan3 = 1.98
    Van3 = 96.0
    San3 = -12.6
    Abn3 = 0.34
    Vbn3 = -36.0
    Sbn3 = 10.5

    Va = 3.0
    Sa = -10.4

    nk = 5
    F = 0.0964853321
    mArea = 3000.0
    d = 0.1
    Car = 0.07
    KD = 0.1

    # ---- 初始条件（完全照你的代码）----
    V0 = -69.9853123603117
    h0 = 0.999439610028142
    n10 = 0.000453598845522021
    n30 = 0.000112234556488220
    Cai0 = 0.0295977873620370

    y0 = (V0, h0, n10, n30, Cai0)

    # ---- step 协议：根据 t 决定 Iapp ----
    def Iapp_of_t(ti):
        return jnp.where(
            ti < interval[0],
            holdI,
            jnp.where(ti < interval[0] + interval[1],
                      holdI + Iapp_test,
                      holdI)
        )

    # ---- 单步 ODE（对应 _derivatives + Euler）----
    def step_fn(carry, ti):
        V, h, n1, n3, Cai = carry

        Iapp = Iapp_of_t(ti)

        # INa
        mmax = 1.0 / (1.0 + jnp.exp((V - Vm) / Sm))
        ah = Aah / jnp.exp((V - Vah) / Sah)
        bh = Abh * (V - Vbh) / (1.0 - jnp.exp((V - Vbh) / Sbh))
        INa = gNa * (mmax ** 3) * h * (V - VNa)

        # IKv1
        an1 = Aan1 * (V - Van1) / (1.0 - jnp.exp((V - Van1) / San1))
        bn1 = Abn1 / jnp.exp((V - Vbn1) / Sbn1)
        IKv1 = gKv1 * (n1 ** 4) * (V - VK)

        # IKv3
        an3 = Aan3 * (V - Van3) / (1.0 - jnp.exp((V - Van3) / San3))
        bn3 = Abn3 / jnp.exp((V - Vbn3) / Sbn3)
        IKv3 = gKv3 * (n3 ** 2) * (V - VK)

        # ICa
        amax = 1.0 / (1.0 + jnp.exp((V - Va) / Sa))
        ICa = gCa * (amax ** 2) * (V - VCa)

        # ISK（Ca 依赖）
        k = (Cai ** nk) / (ksk ** nk + Cai ** nk)
        ISK = gSK * k * (V - VK)

        # Ileak
        Ileak = gleak * (V - Vleak)

        # dV/dt
        dVdt = (-Ileak - INa - IKv1 - IKv3 - ICa - ISK + Iapp) / Cm

        # gating
        dhdt = ah * (1.0 - h) - bh * h
        dn1dt = an1 * (1.0 - n1) - bn1 * n1
        dn3dt = an3 * (1.0 - n3) - bn3 * n3

        # Ca dynamics
        dCaidt = (-ICa / (2.0 * F * mArea * d) - pgamma * (Cai - Car)) / (1.0 + Bt / KD)

        # Euler 更新
        Vn = V + dt * dVdt
        hn = h + dt * dhdt
        n1n = n1 + dt * dn1dt
        n3n = n3 + dt * dn3dt
        Cain = Cai + dt * dCaidt

        # 电压裁剪（和 runHHmodel_STEP_py 一致）
        Vn = jnp.clip(Vn, -120.0, 80.0)

        new_state = (Vn, hn, n1n, n3n, Cain)
        return new_state, Vn

    # ---- scan 积分 ----
    _, V_trace = jax.lax.scan(step_fn, y0, t)

    return t, V_trace




# ============================================================
# 2. spike 检测
# ============================================================
def detect_spikes(V, threshold=-20):
    V = np.asarray(V)
    peaks = np.where(
        (V[1:-1] > threshold) &
        (V[1:-1] > V[:-2]) &
        (V[1:-1] > V[2:])
    )[0]
    return peaks


# ============================================================
# 3. firing stats（核心统计特征）
# ============================================================
def firing_stats(t, V, threshold=-20):
    V = np.asarray(V)
    t = np.asarray(t)

    peaks = detect_spikes(V, threshold)
    if len(peaks) < 2:
        return {
            "spike_count": len(peaks),
            "rate_head": 0.0,
            "rate_tail": 0.0,
            "rate_ratio": 0.0,
            "isi_ratio": 1.0,
        }

    spike_times = t[peaks]
    isi = np.diff(spike_times)

    T0, T1 = t[0], t[-1]
    T = T1 - T0

    head_mask = (spike_times >= T0) & (spike_times < T0 + T/3)
    tail_mask = (spike_times >= T0 + 2*T/3) & (spike_times <= T1)

    rate_head = head_mask.sum() / (T/3/1000)
    rate_tail = tail_mask.sum() / (T/3/1000)
    rate_ratio = rate_tail / (rate_head + 1e-6)

    if len(isi) >= 4:
        n = len(isi)
        isi_head = isi[:max(1, n//3)].mean()
        isi_tail = isi[-max(1, n//3):].mean()
        isi_ratio = isi_tail / (isi_head + 1e-6)
    else:
        isi_ratio = 1.0

    return {
        "spike_count": len(peaks),
        "rate_head": rate_head,
        "rate_tail": rate_tail,
        "rate_ratio": rate_ratio,
        "isi_ratio": isi_ratio,
    }


# ============================================================
# 4. 模式 loss（基于统计特征）
# ============================================================
def mode_loss_stats(fm, fd):
    loss = 0.0

    # spike 数量差异
    loss += 50 * abs(fm["spike_count"] - fd["spike_count"])

    # ⭐ 强制发 spike 惩罚（关键增强）
    # 如果数据 spike_count > 5，而模型 spike_count < 2，则说明模型掉进“无 spike 区域”
    if fd["spike_count"] > 5 and fm["spike_count"] < 2:
        loss += 3000

    loss += 20 * abs(fm["rate_head"] - fd["rate_head"])
    loss += 20 * abs(fm["rate_tail"] - fd["rate_tail"])
    loss += 50 * abs(fm["rate_ratio"] - fd["rate_ratio"])
    loss += 50 * abs(fm["isi_ratio"] - fd["isi_ratio"])

    return loss



# ============================================================
# 5. 总 loss（模式 + MSE）
# ============================================================
def compute_loss(params, dataset):
    Bt, gSK, ksk = params["Bt"], params["gSK"], params["ksk"]

    total = 0.0
    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]

        t_model, V_model = runHHmodel_STEP_pvin_jax(Bt, gSK, ksk, Iapp)

        fd = firing_stats(t_data, V_data)
        fm = firing_stats(t_model, V_model)

        L_mode = mode_loss_stats(fm, fd)

        # 全局 MSE
        V_interp = np.interp(t_data, t_model, V_model)
        L_mse = np.mean((V_interp - V_data)**2)

        # ⭐ 后半段 MSE（关键增强）
        mask = (t_data > 200) & (t_data < 350)
        L_tail = np.mean((V_interp[mask] - V_data[mask])**2)

        total += L_mode + 100 * L_mse + 200 * L_tail

    return total



# ============================================================
# 6. GA 优化器
# ============================================================
import random

def random_params():
    return {
        "Bt": random.uniform(1, 100),
        "gSK": random.uniform(5, 30),
        "ksk": random.uniform(0.1, 1.5)
    }

def mutate(p, scale=1.0):
    return {
        "Bt": np.clip(p["Bt"] + random.uniform(-20*scale, 20*scale), 1, 100),
        "gSK": np.clip(p["gSK"] + random.uniform(-5*scale, 5*scale), 5, 30),
        "ksk": np.clip(p["ksk"] + random.uniform(-0.5*scale, 0.5*scale), 0.1, 1.5)
    }
def mutate_multi(p, scale=1.0):
    children = []
    for s in [scale, scale*2, scale*4]:
        children.append({
            "Bt": np.clip(p["Bt"] + random.uniform(-20*s, 20*s), 1, 100),
            "gSK": np.clip(p["gSK"] + random.uniform(-5*s, 5*s), 5, 30),
            "ksk": np.clip(p["ksk"] + random.uniform(-0.5*s, 0.5*s), 0.1, 1.5)
        })
    return children


def run_ga(dataset, generations=40, pop_size=20):
    population = [random_params() for _ in range(pop_size)]

    best_loss = 1e99
    best_params = None

    for gen in range(generations):

        scored = [(compute_loss(p, dataset), p) for p in population]
        scored.sort(key=lambda x: x[0])

        print(f"[Gen {gen}] best loss = {scored[0][0]:.3f}, params = {scored[0][1]}")

        if scored[0][0] < best_loss:
            best_loss = scored[0][0]
            best_params = scored[0][1]

        survivors = [p for _, p in scored[:pop_size//2]]

        # 退火式突变幅度
        scale = max(0.2, 1 - gen / generations)

        # ⭐ 多点突变
        new_pop = survivors.copy()
        while len(new_pop) < pop_size:
            parent = random.choice(survivors)
            new_pop.extend(mutate_multi(parent, scale=scale))

        population = new_pop[:pop_size]

        # ⭐ 随机重启（防止早熟）
        if gen % 10 == 0:
            for _ in range(3):
                population.append(random_params())

    return best_loss, best_params



# ============================================================
# 7. 可视化
# ============================================================
def plot_fit(best_params, dataset, Iapp=200):
    t_data = dataset[Iapp]["t"]
    V_data = dataset[Iapp]["V"]

    # ⭐ 注意：runHHmodel_STEP_pvin_jax 的参数名是 Iapp_test
    t_model, V_model = runHHmodel_STEP_pvin_jax(
        Bt=best_params["Bt"],
        gSK=best_params["gSK"],
        ksk=best_params["ksk"],
        Iapp_test=Iapp
    )

    # 插值到数据时间轴
    V_interp = np.interp(t_data, t_model, V_model)

    # ⭐ 画图（更清晰）
    plt.figure(figsize=(10,4))
    plt.plot(t_data, V_data, 'k', linewidth=1.2, label="data")
    plt.plot(t_data, V_interp, 'r--', linewidth=1.2, label="fit")

    plt.title(f"Fit result @ {Iapp} pA\n"
              f"Bt={best_params['Bt']:.2f}, gSK={best_params['gSK']:.2f}, ksk={best_params['ksk']:.3f}")
    plt.xlabel("Time (ms)")
    plt.ylabel("V (mV)")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 8. 主程序入口
# ============================================================
if __name__ == "__main__":
    dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
    dataset = {200: dataset[200]}   # 只拟合 200 pA

    best_loss, best_params = run_ga(dataset,generations=200)
    print("Final best:", best_loss, best_params)

    plot_fit(best_params, dataset)
