import numpy as np
import random
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pywt

# ============================
# JAX 加速版 HH 模型
# ============================
@jax.jit
def runHHmodel_STEP_jax(Bt, gSK, ksk, Iapp_test, dt=0.001, T=1000.0):
    steps = int(T / dt)

    V = -65.0
    m = 0.05
    h = 0.6
    n = 0.32
    s = 0.0

    def hh_step(carry, _):
        V, m, h, n, s = carry

        Iapp = Iapp_test

        am = 0.1 * (V + 40) / (1 - jnp.exp(-(V + 40) / 10))
        bm = 4.0 * jnp.exp(-(V + 65) / 18)
        ah = 0.07 * jnp.exp(-(V + 65) / 20)
        bh = 1 / (1 + jnp.exp(-(V + 35) / 10))
        an = 0.01 * (V + 55) / (1 - jnp.exp(-(V + 55) / 10))
        bn = 0.125 * jnp.exp(-(V + 65) / 80)

        m = m + dt * (am * (1 - m) - bm * m)
        h = h + dt * (ah * (1 - h) - bh * h)
        n = n + dt * (an * (1 - n) - bn * n)

        gNa = 120.0
        gK = 36.0
        gL = 0.3
        ENa = 50.0
        EK = -77.0
        EL = -54.4

        s_inf = 1 / (1 + jnp.exp(-(V - Bt) / ksk))
        s = s + dt * (s_inf - s) / gSK

        INa = gNa * m**3 * h * (V - ENa)
        IK = gK * n**4 * (V - EK)
        ISK = gSK * s * (V - EK)
        IL = gL * (V - EL)

        dV = Iapp - (INa + IK + ISK + IL)
        V = V + dt * dV

        return (V, m, h, n, s), V

    init = (V, m, h, n, s)
    _, V_trace = jax.lax.scan(hh_step, init, None, length=steps)

    t = jnp.arange(steps) * dt
    return t, V_trace


# ============================
# spike 特征（频率模式）
# ============================
def extract_features(t, V):
    V = np.asarray(V)
    t = np.asarray(t)

    spikes = np.where((V[1:-1] > 0) & (V[1:-1] > V[:-2]) & (V[1:-1] > V[2:]))[0]
    spike_times = t[spikes]

    spike_count = len(spike_times)
    first_isi = spike_times[1] - spike_times[0] if spike_count >= 2 else 999.0

    steady_spikes = spike_times[spike_times > (t[-1] - 100)]
    steady_rate = len(steady_spikes) / 0.1

    return {"spike_count": spike_count, "first_isi": first_isi, "steady_rate": steady_rate}


# ============================
# 极快小波能量（卷积实现）
# ============================
def fast_wavelet_energy(V):
    V = np.asarray(V)
    kernel = np.array([-1, -2, 0, 2, 1])
    conv = np.convolve(V, kernel, mode='same')
    return np.sum(conv * conv)


# ============================
# 小波五特征（全轨迹版）
# ============================
def fast_wavelet_features(V, wavelet='db4', level=None):
    V = np.asarray(V)

    # 自动选择 level
    if level is None:
        L = len(V)
        if L < 16:
            level = 1
        elif L < 32:
            level = 2
        else:
            level = 3

    coeffs = pywt.wavedec(V, wavelet, level=level)

    # 系数数量 = level + 1
    # cA, cD(level), ..., cD1
    cA = coeffs[0]
    details = coeffs[1:]

    # 高频能量 = 最后一层 detail
    HF_E = np.sum(details[-1]**2)

    # 中频能量 = 中间所有 detail
    if len(details) >= 2:
        MF_E = np.sum(details[-2]**2)
    else:
        MF_E = 0.0

    # 低频能量 = cA
    LF_E = np.sum(cA**2)

    # 高频 slope / centroid 用最高频 detail
    cD1 = details[-1]
    x = np.arange(len(cD1))
    HF_slope = np.polyfit(x, np.abs(cD1), 1)[0] if len(cD1) > 2 else 0.0
    HF_centroid = (x * np.abs(cD1)).sum() / (np.abs(cD1).sum() + 1e-8)

    return np.array([HF_E, MF_E, LF_E, HF_slope, HF_centroid])


# ============================
# spike-level 小波特征（真正用来分模式）
# ============================
def spike_wavelet_features(V, t, window=5):
    V = np.asarray(V)
    t = np.asarray(t)

    peaks = np.where((V[1:-1] > 0) & (V[1:-1] > V[:-2]) & (V[1:-1] > V[2:]))[0]
    if len(peaks) == 0:
        return np.zeros(5)

    feats = []
    for p in peaks:
        left  = max(0, p - window)
        right = min(len(V), p + window)
        seg = V[left:right]

        if len(seg) < 8:
            continue

        feats.append(fast_wavelet_features(seg))

    if len(feats) == 0:
        return np.zeros(5)

    return np.mean(feats, axis=0)



# ============================
# 小波能量 loss（可选）
# ============================
def wavelet_energy_loss(V_model, V_data):
    Em = fast_wavelet_energy(V_model)
    Ed = fast_wavelet_energy(V_data)
    return (Em - Ed)**2


# ============================
# 小波特征 loss（全轨迹形态对齐，可先关掉）
# ============================
def wavelet_feature_loss(V_model, V_data):
    fm = fast_wavelet_features(V_model)
    fd = fast_wavelet_features(V_data)

    fm = fm[[0,1,3,4]]   # HF_E, MF_E, HF_slope, HF_centroid
    fd = fd[[0,1,3,4]]

    mean = np.array([1e5, 5e4, 1.0, 50.0])
    std  = np.array([5e4, 2e4, 0.5, 20.0])

    fm = (fm - mean) / std
    fd = (fd - mean) / std

    weights = np.array([2.0, 1.0, 3.0, 3.0])
    return np.sum(weights * np.abs(fm - fd))


# ============================
# 模式分类惩罚：用 spike-level 特征
# ============================
def mode_penalty(V_model, t_model, cci_center, naive_center):
    f = spike_wavelet_features(V_model, t_model)[[0,3,4]]  # HF_E, HF_slope, HF_centroid

    d_cci = np.linalg.norm(f - cci_center)
    d_naive = np.linalg.norm(f - naive_center)

    # 惩罚靠近 Naive，奖励靠近 CCI
    return d_naive - d_cci


# ============================
# 单轨迹 loss（先用简化版，保证有方向）
# ============================
def compute_loss(V_model, t_model, V_data, t_data, fm, fd, cci_center, naive_center):
    # spike 模式 loss（频率/ISI/稳态频率）
    mode_loss = (
        5.0 * abs(fm["spike_count"] - fd["spike_count"]) +
        1.0 * abs(fm["first_isi"] - fd["first_isi"]) +
        1.0 * abs(fm["steady_rate"] - fd["steady_rate"])
    )

    # 模式分类 loss（真正拉开 CCI vs Naive）
    mode_cls = mode_penalty(V_model, t_model, cci_center, naive_center)

    # 可以先不用能量和 MSE，等模式对了再加
    return (
        3.0 * mode_loss +
        200.0 * mode_cls
    )


# ============================
# 多轨迹 loss
# ============================
def compute_total_loss(params, dataset, cci_center, naive_center):
    total_loss = 0.0

    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        fd = extract_features(t_data, V_data)

        t_model, V_model = runHHmodel_STEP_jax(
            params["Bt"], params["gSK"], params["ksk"], Iapp
        )
        t_model = np.array(t_model)
        V_model = np.array(V_model)

        fm = extract_features(t_model, V_model)

        loss = compute_loss(V_model, t_model, V_data, t_data, fm, fd, cci_center, naive_center)
        total_loss += loss

    return total_loss


# ============================
# 计算 CCI / Naive spike-level 特征中心（只用 200 pA）
# ============================
def compute_feature_centers(dataset_cci, dataset_naive, Iapp=200):
    Vc = dataset_cci[Iapp]["V"]
    tc = dataset_cci[Iapp]["t"]
    Vn = dataset_naive[Iapp]["V"]
    tn = dataset_naive[Iapp]["t"]

    fc = spike_wavelet_features(Vc, tc)[[0,3,4]]
    fn = spike_wavelet_features(Vn, tn)[[0,3,4]]

    return fc, fn


# ============================
# GA 主循环：高变异率 + 重启机制
# ============================
def run_ga_fit(dataset, cci_center, naive_center, generations=40, pop_size=12):

    Bt_range  = (1.0, 100.0)
    gSK_range = (5.0, 30.0)
    ksk_range = (0.1, 1.5)

    def random_individual():
        return {
            "Bt":  random.uniform(*Bt_range),
            "gSK": random.uniform(*gSK_range),
            "ksk": random.uniform(*ksk_range)
        }

    population = [random_individual() for _ in range(pop_size)]

    no_improve_count = 0
    global_best_loss = float("inf")
    global_best_ind  = None

    for gen in range(generations):
        print(f"\n==================== Gen {gen} ====================")

        scored = []
        for ind in population:
            loss = compute_total_loss(ind, dataset, cci_center, naive_center)
            scored.append((loss, ind))

        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]

        print(f"Gen {gen} best loss = {best_loss:.4f}, params = {best_ind}")

        if best_loss < global_best_loss:
            global_best_loss = best_loss
            global_best_ind  = best_ind
            no_improve_count = 0
        else:
            no_improve_count += 1

        if no_improve_count >= 5:
            print(">>> No improvement for 5 generations, restarting population...")
            population = [random_individual() for _ in range(pop_size)]
            population[0] = global_best_ind
            no_improve_count = 0
            continue

        survivors = [x[1] for x in scored[:pop_size//2]]

        new_pop = []
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(survivors, 2)

            child = {
                "Bt":  (p1["Bt"] + p2["Bt"]) / 2,
                "gSK": (p1["gSK"] + p2["gSK"]) / 2,
                "ksk": (p1["ksk"] + p2["ksk"]) / 2
            }

            if random.random() < 0.8:
                child["Bt"]  += random.uniform(-20, 20)
                child["gSK"] += random.uniform(-5, 5)
                child["ksk"] += random.uniform(-0.3, 0.3)

            child["Bt"]  = np.clip(child["Bt"],  *Bt_range)
            child["gSK"] = np.clip(child["gSK"], *gSK_range)
            child["ksk"] = np.clip(child["ksk"], *ksk_range)

            new_pop.append(child)

        population = new_pop

    return global_best_loss, global_best_ind


# ============================
# 可视化：看一下最终拟合波形
# ============================
def plot_best_trace(best_params, dataset, Iapp=200):
    data = dataset[Iapp]
    t_data, V_data = data["t"], data["V"]

    t_model, V_model = runHHmodel_STEP_jax(
        best_params["Bt"], best_params["gSK"], best_params["ksk"], Iapp
    )
    t_model = np.array(t_model)
    V_model = np.array(V_model)

    plt.figure(figsize=(8,4))
    plt.plot(t_data, V_data, label="data (true)", color="k")
    plt.plot(t_model, V_model, "--", label="fit (GA)", color="r")
    plt.xlim(800, 1000)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================
# 主程序
# ============================
if __name__ == "__main__":
    dataset_cci   = np.load("PVIN_cci_step.npy",   allow_pickle=True).item()
    dataset_naive = np.load("PVIN_naive_step.npy", allow_pickle=True).item()

    cci_center, naive_center = compute_feature_centers(dataset_cci, dataset_naive, Iapp=200)
    print("CCI spike center:", cci_center)
    print("Naive spike center:", naive_center)

    filtered_dataset = {200: dataset_cci[200]}

    best_loss, best_params = run_ga_fit(filtered_dataset, cci_center, naive_center)
    print("\nFinal best loss:", best_loss)
    print("Final best parameters:", best_params)

    plot_best_trace(best_params, dataset_cci, Iapp=200)
