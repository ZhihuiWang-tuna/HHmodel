import numpy as np
import random
import time
import PINV
import matplotlib.pyplot as plt

# ============================
# Step 拟合得到的中心参数
# ============================
Bt0  = 50
gSK0 = 15
ksk0 = 0.5

# ============================
# 全局缓存
# ============================
simulate_cache = {}

# ============================
# spike 特征
# ============================
def extract_features(t, V):
    spikes = np.where((V[1:-1] > 0) & (V[1:-1] > V[:-2]) & (V[1:-1] > V[2:]))[0]
    spike_times = t[spikes]

    spike_count = len(spike_times)
    first_isi = spike_times[1] - spike_times[0] if spike_count >= 2 else 999

    steady_spikes = spike_times[spike_times > (t[-1] - 100)]
    steady_rate = len(steady_spikes) / 0.1

    return {
        "spike_count": spike_count,
        "first_isi": first_isi,
        "steady_rate": steady_rate
    }

# ============================
# 极快小波能量（卷积实现）
# ============================
def fast_wavelet_energy(V):
    kernel = np.array([-1, -2, 0, 2, 1])
    conv = np.convolve(V, kernel, mode='same')
    energy = np.sum(conv * conv)
    return energy

# ============================
# 小波 loss（计时）
# ============================
def wavelet_loss(V_model, V_data):
    t0 = time.time()
    Em = fast_wavelet_energy(V_model)
    Ed = fast_wavelet_energy(V_data)
    wl = (Em - Ed)**2
    print(f"      wavelet_energy_time = {time.time() - t0:.4f}s")
    return wl

# ============================
# 缓存包装（计时）
# ============================
def simulate_with_cache(params, Iapp):
    key = (round(params["Bt"],2), round(params["gSK"],2), round(params["ksk"],3), Iapp)
    if key in simulate_cache:
        return simulate_cache[key]

    t0 = time.time()
    t, V, I = PINV.runHHmodel_STEP_py(
        Bt=params["Bt"],
        gSK=params["gSK"],
        ksk=params["ksk"],
        Iapp_test=Iapp,
        dt=0.001,
        plot=False
    )
    print(f"      simulate_time = {time.time() - t0:.4f}s")

    simulate_cache[key] = (t, V, I)
    return t, V, I

# ============================
# 单轨迹 loss（计时）
# ============================
def compute_loss(V_model, V_data, fm, fd):

    t0 = time.time()
    wl = wavelet_loss(V_model, V_data)
    print(f"      wavelet_loss_time = {time.time() - t0:.4f}s")

    t1 = time.time()
    mode_loss = (
        5 * abs(fm["spike_count"] - fd["spike_count"]) +
        1 * abs(fm["first_isi"] - fd["first_isi"]) +
        1 * abs(fm["steady_rate"] - fd["steady_rate"])
    )
    print(f"      mode_loss_time = {time.time() - t1:.4f}s")

    t2 = time.time()
    min_len = min(len(V_model), len(V_data))
    mse = np.mean((V_model[:min_len] - V_data[:min_len])**2)
    print(f"      mse_time = {time.time() - t2:.4f}s")

    return 3.0 * mode_loss + 5.0 * wl + 0.1 * mse

# ============================
# 多轨迹 loss（计时）
# ============================
def compute_total_loss(params, dataset):
    total_loss = 0

    for Iapp, data in dataset.items():
        print(f"    Iapp = {Iapp}")

        t0 = time.time()
        t_data, V_data = data["t"], data["V"]
        fd = extract_features(t_data, V_data)
        print(f"      extract_features(data) = {time.time() - t0:.4f}s")

        t1 = time.time()
        t_model, V_model, I_model = simulate_with_cache(params, Iapp)
        print(f"      simulate_with_cache_time = {time.time() - t1:.4f}s")

        t2 = time.time()
        fm = extract_features(t_model, V_model)
        print(f"      extract_features(model) = {time.time() - t2:.4f}s")

        t3 = time.time()
        loss = compute_loss(V_model, V_data, fm, fd)
        print(f"      compute_loss_time = {time.time() - t3:.4f}s")

        total_loss += loss

    return total_loss

# ============================
# GA 主循环（计时）
# ============================
def run_ga_fit(dataset, generations=20, pop_size=10):

    population = []
    for _ in range(pop_size):
        population.append({
            "Bt":  Bt0  + random.uniform(-20, 20),
            "gSK": gSK0 + random.uniform(-5, 5),
            "ksk": ksk0 + random.uniform(-0.5, 0.5)
        })

    best_losses = []

    for gen in range(generations):
        print(f"\n==================== Gen {gen} ====================")
        gen_start = time.time()

        scored = []
        for ind in population:
            t0 = time.time()
            loss = compute_total_loss(ind, dataset)
            print(f"    individual_time = {time.time() - t0:.4f}s")
            scored.append((loss, ind))

        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]
        best_losses.append(best_loss)

        print(f"Gen {gen} best loss = {best_loss:.4f}, params = {best_ind}")
        print(f"Gen {gen} total_time = {time.time() - gen_start:.2f}s")

        survivors = [x[1] for x in scored[:pop_size//2]]

        new_pop = []
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(survivors, 2)
            child = {
                "Bt":  (p1["Bt"] + p2["Bt"]) / 2,
                "gSK": (p1["gSK"] + p2["gSK"]) / 2,
                "ksk": (p1["ksk"] + p2["ksk"]) / 2
            }
            if random.random() < 0.3:
                child["Bt"]  += random.uniform(-5, 5)
                child["gSK"] += random.uniform(-1, 1)
                child["ksk"] += random.uniform(-0.1, 0.1)
            new_pop.append(child)

        population = new_pop

    return scored[0]

# ============================
# 运行 GA
# ============================
dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
filtered_dataset = {200: dataset[200]}

best_loss, best_params = run_ga_fit(filtered_dataset)
print("Final best parameters:", best_params)
