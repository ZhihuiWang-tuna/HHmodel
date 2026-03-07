import numpy as np
import random
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pywt
import PINV

# ============================================================
# JAX 加速 HH 模型
# ============================================================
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


# ============================================================
# spike 频率特征
# ============================================================
def extract_features(t, V):
    V = np.asarray(V)
    t = np.asarray(t)

    spikes = np.where((V[1:-1] > 0) &
                      (V[1:-1] > V[:-2]) &
                      (V[1:-1] > V[2:]))[0]
    spike_times = t[spikes]

    spike_count = len(spike_times)
    first_isi = spike_times[1] - spike_times[0] if spike_count >= 2 else 999.0

    steady_spikes = spike_times[spike_times > (t[-1] - 100)]
    steady_rate = len(steady_spikes) / 0.1

    return {
        "spike_count": spike_count,
        "first_isi": first_isi,
        "steady_rate": steady_rate
    }


# ============================================================
# 自适应小波五特征
# ============================================================
def fast_wavelet_features(V, wavelet='db4', level=None):
    V = np.asarray(V)

    if level is None:
        L = len(V)
        if L < 16:
            level = 1
        elif L < 32:
            level = 2
        else:
            level = 3

    coeffs = pywt.wavedec(V, wavelet, level=level)
    cA = coeffs[0]
    details = coeffs[1:]

    HF_E = np.sum(details[-1]**2)
    MF_E = np.sum(details[-2]**2) if len(details) >= 2 else 0.0
    LF_E = np.sum(cA**2)

    cD1 = details[-1]
    x = np.arange(len(cD1))
    HF_slope = np.polyfit(x, np.abs(cD1), 1)[0] if len(cD1) > 2 else 0.0
    HF_centroid = (x * np.abs(cD1)).sum() / (np.abs(cD1).sum() + 1e-8)

    return np.array([HF_E, MF_E, LF_E, HF_slope, HF_centroid])


# ============================================================
# spike-level 小波特征（模式空间）
# ============================================================
def spike_wavelet_features(V, t, window=5):
    V = np.asarray(V)
    t = np.asarray(t)

    peaks = np.where((V[1:-1] > 0) &
                      (V[1:-1] > V[:-2]) &
                      (V[1:-1] > V[2:]))[0]

    if len(peaks) == 0:
        return np.zeros(5)

    feats = []
    for p in peaks:
        left = max(0, p - window)
        right = min(len(V), p + window)
        seg = V[left:right]
        if len(seg) < 8:
            continue
        feats.append(fast_wavelet_features(seg))

    if len(feats) == 0:
        return np.zeros(5)

    return np.mean(feats, axis=0)


def mode_feature(V, t):
    f = spike_wavelet_features(V, t)
    return f[[0, 3, 4]]  # HF_E, HF_slope, HF_centroid


# ============================================================
# 模式惩罚（ratio-based 强分类器）
# ============================================================
def mode_penalty(V_model, t_model, cci_center, naive_center):
    f = mode_feature(V_model, t_model)
    d_cci = np.linalg.norm(f - cci_center)
    d_naive = np.linalg.norm(f - naive_center)

    ratio = d_cci / (d_naive + 1e-8)

    if ratio > 1.0:
        return 1000.0 * ratio
    else:
        return ratio


# ============================================================
# 稳态窗口 MSE（细节对齐）
# ============================================================
def window_mse(V_model, V_data, t_model, t_data, window=200.0):
    t_data = np.asarray(t_data)
    V_data = np.asarray(V_data)
    t_model = np.asarray(t_model)
    V_model = np.asarray(V_model)

    mask_d = t_data > (t_data[-1] - window)
    mask_m = t_model > (t_model[-1] - window)

    Vd = V_data[mask_d]
    Vm = V_model[mask_m]

    L = min(len(Vd), len(Vm))
    if L == 0:
        return 0.0
    return np.mean((Vm[:L] - Vd[:L])**2)


# ============================================================
# spike 形状 loss
# ============================================================
def spike_shape_loss(V_model, t_model, V_data, t_data):
    fm = spike_wavelet_features(V_model, t_model)
    fd = spike_wavelet_features(V_data, t_data)
    return np.sum(np.abs(fm - fd))


# ============================================================
# ⭐ 强制 spike 数量惩罚（禁止无 spike 解）
# ============================================================
def spike_count_penalty(fm, fd):
    if fm["spike_count"] == 0:
        return 50000   # 只惩罚无 spike
    return 10 * abs(fm["spike_count"] - fd["spike_count"])


# ============================================================
# 阶段 1：只看模式
# ============================================================
def compute_loss_stage1(V_model, t_model, V_data, t_data, cci_center, naive_center):
    return mode_penalty(V_model, t_model, cci_center, naive_center)


# ============================================================
# 阶段 2：波形细节拟合（不再使用模式 loss）
# ============================================================
def compute_loss_stage2(V_model, t_model, V_data, t_data, cci_center, naive_center):
    V_model = np.asarray(V_model)
    V_data  = np.asarray(V_data)
    t_model = np.asarray(t_model)
    t_data  = np.asarray(t_data)

    # 基本特征
    fm = extract_features(t_model, V_model)
    fd = extract_features(t_data, V_data)

    # 1）禁止无 spike，但不主导数值
    def spike_count_penalty(fm, fd):
        if fm["spike_count"] == 0:
            return 5e4   # 只惩罚“完全不放电”
        return 50 * abs(fm["spike_count"] - fd["spike_count"])

    sc_pen = spike_count_penalty(fm, fd)

    # 2）轻量频率约束（只是辅助）
    freq_loss = (
        1.0 * abs(fm["first_isi"]   - fd["first_isi"]) +
        1.0 * abs(fm["steady_rate"] - fd["steady_rate"])
    )

    # 3）主导项：全程波形 MSE
    L = min(len(V_model), len(V_data))
    mse_full = np.mean((V_model[:L] - V_data[:L])**2)

    # 4）尾部稳态 MSE（辅助）
    mse_tail = window_mse(V_model, V_data, t_model, t_data, window=200.0)

    # 5）小波形状只做很轻的正则（防止特别离谱）
    shape = spike_shape_loss(V_model, t_model, V_data, t_data)

    # ⭐ 最终 loss：波形主导
    return (
        sc_pen +                 # 禁止无 spike
        10.0 * freq_loss +       # 频率轻约束
        1000.0 * mse_full +      # ★ 主导：全程 MSE
        500.0 * mse_tail +       # 辅助：尾部稳态
        0.01 * shape             # 很轻的小波正则
    )



# ============================================================
# 多轨迹 loss 封装
# ============================================================
def compute_total_loss_stage1(params, dataset, cci_center, naive_center):
    total = 0.0
    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        t_model, V_model = runHHmodel_STEP_jax(params["Bt"], params["gSK"], params["ksk"], Iapp)
        total += compute_loss_stage1(np.array(V_model), np.array(t_model),
                                     V_data, t_data, cci_center, naive_center)
    return total


def compute_total_loss_stage2(params, dataset, cci_center, naive_center):
    total = 0.0
    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        t_model, V_model = runHHmodel_STEP_jax(params["Bt"], params["gSK"], params["ksk"], Iapp)
        total += compute_loss_stage2(np.array(V_model), np.array(t_model),
                                     V_data, t_data, cci_center, naive_center)
    return total


# ============================================================
# 计算 CCI / Naive 模式中心（200 pA）
# ============================================================
def compute_feature_centers(dataset_cci, dataset_naive, Iapp=200):
    Vc = dataset_cci[Iapp]["V"]
    tc = dataset_cci[Iapp]["t"]
    Vn = dataset_naive[Iapp]["V"]
    tn = dataset_naive[Iapp]["t"]

    fc = mode_feature(Vc, tc)
    fn = mode_feature(Vn, tn)

    return fc, fn


# ============================================================
# 阶段 1 GA：大范围 + 高变异 + 大重启
# ============================================================
def run_ga_stage1(dataset, cci_center, naive_center,
                  generations=40, pop_size=16):

    Bt_range  = (1.0, 100.0)
    gSK_range = (5.0, 30.0)
    ksk_range = (0.1, 1.5)

    MODE_GOOD_THRESHOLD = 0.01

    def random_individual():
        return {
            "Bt":  random.uniform(*Bt_range),
            "gSK": random.uniform(*gSK_range),
            "ksk": random.uniform(*ksk_range)
        }

    population = [random_individual() for _ in range(pop_size)]

    global_best_loss = float("inf")
    global_best_ind = None
    no_improve = 0

    for gen in range(generations):
        print(f"\n[Stage 1] Gen {gen}")
        scored = []
        for ind in population:
            loss = compute_total_loss_stage1(ind, dataset, cci_center, naive_center)
            scored.append((loss, ind))

        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]
        print(f"[Stage 1] best loss = {best_loss:.6f}, params = {best_ind}")

        if best_loss < global_best_loss:
            global_best_loss = best_loss
            global_best_ind = best_ind
            no_improve = 0
        else:
            no_improve += 1

        if global_best_loss < MODE_GOOD_THRESHOLD:
            print("[Stage 1] Mode good enough, stop early.")
            break

        if no_improve >= 5:
            print("[Stage 1] No improvement 5 gens → FULL RESTART")
            population = [random_individual() for _ in range(pop_size)]
            population[0] = global_best_ind
            no_improve = 0
            continue

        survivors = [x[1] for x in scored[:pop_size // 2]]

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


# ============================================================
# 阶段 2 GA：小范围 + 低变异 + 小重启
# ============================================================
def run_ga_stage2(dataset, cci_center, naive_center,
                  base_params,
                  generations=40, pop_size=16,
                  Bt_delta=10, gSK_delta=10.0, ksk_delta=0.3):

    Bt_range  = (max(1.0, base_params["Bt"]  - Bt_delta),
                 min(100.0, base_params["Bt"] + Bt_delta))
    gSK_range = (max(5.0, base_params["gSK"] - gSK_delta),
                 min(30.0, base_params["gSK"] + gSK_delta))
    ksk_range = (max(0.1, base_params["ksk"] - ksk_delta),
                 min(1.5, base_params["ksk"] + ksk_delta))

    def random_local():
        return {
            "Bt":  random.uniform(*Bt_range),
            "gSK": random.uniform(*gSK_range),
            "ksk": random.uniform(*ksk_range)
        }

    population = [random_local() for _ in range(pop_size)]
    population[0] = dict(base_params)

    global_best_loss = float("inf")
    global_best_ind = None
    no_improve = 0

    for gen in range(generations):
        print(f"\n[Stage 2] Gen {gen}")
        scored = []
        for ind in population:
            loss = compute_total_loss_stage2(ind, dataset, cci_center, naive_center)
            scored.append((loss, ind))

        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]
        print(f"[Stage 2] best loss = {best_loss:.6f}, params = {best_ind}")

        if best_loss < global_best_loss:
            global_best_loss = best_loss
            global_best_ind = best_ind
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= 5:
            print("[Stage 2] No improvement 5 gens → LOCAL RESTART")
            population = [random_local() for _ in range(pop_size)]
            population[0] = global_best_ind
            no_improve = 0
            continue

        survivors = [x[1] for x in scored[:pop_size // 2]]

        new_pop = []
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(survivors, 2)
            child = {
                "Bt":  (p1["Bt"] + p2["Bt"]) / 2,
                "gSK": (p1["gSK"] + p2["gSK"]) / 2,
                "ksk": (p1["ksk"] + p2["ksk"]) / 2
            }
            if random.random() < 0.3:
                child["Bt"]  += random.uniform(-1, 1)
                child["gSK"] += random.uniform(-1, 1)
                child["ksk"] += random.uniform(-0.02, 0.02)

            child["Bt"]  = np.clip(child["Bt"],  *Bt_range)
            child["gSK"] = np.clip(child["gSK"], *gSK_range)
            child["ksk"] = np.clip(child["ksk"], *ksk_range)

            new_pop.append(child)

        population = new_pop

    return global_best_loss, global_best_ind


# ============================================================
# 可视化最终拟合
# ============================================================
def plot_best_trace(best_params, dataset, Iapp=200):
    data = dataset[Iapp]
    t_data, V_data = data["t"], data["V"]

    t_model, V_model, _ = PINV.runHHmodel_STEP_py(
        Bt=best_params["Bt"],
        gSK=best_params["gSK"],
        ksk=best_params["ksk"],
        Iapp_test=Iapp,
        dt=0.01,
        plot=False
    )

    t_model = np.asarray(t_model)
    V_model = np.asarray(V_model)

    plt.figure(figsize=(8, 4))
    plt.plot(t_data, V_data, label="data (true)", color="k")
    plt.plot(t_model, V_model, "--", label="fit (GA)", color="r")
    plt.xlim(0, 400)
    plt.legend()
    plt.tight_layout()
    plt.show()



# ============================================================
# 主程序入口
# ============================================================
if __name__ == "__main__":

    # 1. 加载数据
    dataset_cci   = np.load("PVIN_cci_step.npy",   allow_pickle=True).item()
    dataset_naive = np.load("PVIN_naive_step.npy", allow_pickle=True).item()

    # 2. 计算 CCI / Naive 模式中心（用于 Stage 1）
    cci_center, naive_center = compute_feature_centers(dataset_cci, dataset_naive, Iapp=200)
    print("CCI mode center:", cci_center)
    print("Naive mode center:", naive_center)

    # 3. 只拟合 CCI 的 200 pA
    filtered_dataset = {200: dataset_cci[200]}

    # ============================================================
    # Stage 1：模式筛选（大范围搜索）
    # ============================================================
    print("\n===== Stage 1: 模式筛选 =====")
    best_loss1, best_params1 = run_ga_stage1(filtered_dataset, cci_center, naive_center)
    print("\n[Stage 1] Final best loss:", best_loss1)
    print("[Stage 1] Final best params:", best_params1)

    # ============================================================
    # Stage 2：波形精细拟合（小范围搜索）
    # ============================================================
    print("\n===== Stage 2: 波形精细拟合 =====")
    best_loss2, best_params2 = run_ga_stage2(filtered_dataset, cci_center, naive_center, best_params1)
    print("\n[Stage 2] Final best loss:", best_loss2)
    print("[Stage 2] Final best params:", best_params2)

    # 4. 绘图
    plot_best_trace(best_params2, dataset_cci, Iapp=200)
