import numpy as np
import random
import PINV
import matplotlib.pyplot as plt

# ============================
# Step 拟合得到的中心参数（关键）
# ============================
Bt0  = 50
gSK0 = 12
ksk0 = 0.8

# ============================
# 全局缓存
# ============================
simulate_cache = {}

# ============================
# 特征提取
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
# 生成 SVD 主成分（只需运行一次）
# ============================
def compute_svd_basis(dataset, k=3):
    traces = []
    for Iapp, data in dataset.items():
        V = data["V"]
        traces.append(V)

    min_len = min(len(v) for v in traces)
    M = np.array([v[:min_len] for v in traces])  # shape (N, T)

    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    V_k = Vt[:k]  # shape (k, T)

    print(f"SVD basis computed: top {k} PCs")
    return V_k

# ============================
# 主成分波形 loss
# ============================
def pc_loss(V_model, V_data, V_k):
    min_len = min(len(V_model), len(V_data))
    V_model = V_model[:min_len]
    V_data  = V_data[:min_len]

    c_model = V_k @ V_model
    c_data  = V_k @ V_data

    return np.sum((c_model - c_data)**2)

# ============================
# 缓存包装
# ============================
def simulate_with_cache(params, Iapp):
    key = (round(params["Bt"],2), round(params["gSK"],2), round(params["ksk"],3), Iapp)
    if key in simulate_cache:
        return simulate_cache[key]

    t, V, I = PINV.runHHmodel_STEP_py(
        Bt=params["Bt"],
        gSK=params["gSK"],
        ksk=params["ksk"],
        Iapp_test=Iapp,
        dt=0.001,
        plot=False
    )
    simulate_cache[key] = (t, V, I)
    return t, V, I

# ============================
# 单轨迹 loss（模式 + 主成分波形）
# ============================
def compute_loss(V_model, V_data, fm, fd, V_k):

    wave_loss = pc_loss(V_model, V_data, V_k)

    mode_loss = 0
    mode_loss += 5 * abs(fm["spike_count"] - fd["spike_count"])
    mode_loss += 1 * abs(fm["first_isi"] - fd["first_isi"])
    mode_loss += 1 * abs(fm["steady_rate"] - fd["steady_rate"])

    alpha = 2.0
    return alpha * mode_loss + wave_loss

# ============================
# 多轨迹 loss
# ============================
def compute_total_loss(params, dataset, V_k):
    total_loss = 0

    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        fd = extract_features(t_data, V_data)

        t_model, V_model, I_model = simulate_with_cache(params, Iapp)
        fm = extract_features(t_model, V_model)

        total_loss += compute_loss(V_model, V_data, fm, fd, V_k)

    return total_loss

# ============================
# GA 主循环（中心化编码 + PC loss）
# ============================
def run_ga_fit(dataset, V_k, generations=80, pop_size=20):

    population = []
    for _ in range(pop_size):
        population.append({
            "Bt":  Bt0  + random.uniform(-20, 20),
            "gSK": gSK0 + random.uniform(-5, 5),
            "ksk": ksk0 + random.uniform(-0.5, 0.5)
        })

    best_losses = []

    for gen in range(generations):
        scored = [(compute_total_loss(ind, dataset, V_k), ind) for ind in population]
        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]
        best_losses.append(best_loss)

        print(f"Gen {gen}, best loss = {best_loss:.4f}, best params = {best_ind}")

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

    plt.plot(best_losses)
    plt.xlabel("Generation")
    plt.ylabel("Best Loss")
    plt.title("GA Training Curve (PC loss)")
    plt.show()

    return scored[0]

# ============================
# 运行 GA
# ============================
dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
filtered_dataset = {200: dataset[200]}

# 计算 SVD 主成分
V_k = compute_svd_basis(filtered_dataset, k=3)

best_loss, best_params = run_ga_fit(filtered_dataset, V_k)
print("Final best parameters:", best_params)
