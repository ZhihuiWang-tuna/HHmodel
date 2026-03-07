import numpy as np
import random
import PINV
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ============================
# Step 拟合得到的中心参数
# ============================
Bt0  = 81.32206489519956
gSK0 = 9.599997109586056
ksk0 = 1.8898253751254634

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
# 仿真 + 缓存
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
# Stage 1：GA 用的 loss（模式主导）
# ============================
def loss_stage1_single_trace(V_model, V_data, fm, fd):
    min_len = min(len(V_model), len(V_data))
    V_model = V_model[:min_len]
    V_data  = V_data[:min_len]

    wave_loss = np.mean((V_model - V_data)**2)

    mode_loss = 0
    mode_loss += 5 * abs(fm["spike_count"] - fd["spike_count"])
    mode_loss += 1 * abs(fm["first_isi"] - fd["first_isi"])
    mode_loss += 1 * abs(fm["steady_rate"] - fd["steady_rate"])

    alpha = 2.0
    return alpha * mode_loss + wave_loss

def compute_total_loss_stage1(params, dataset):
    total_loss = 0
    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        fd = extract_features(t_data, V_data)

        t_model, V_model, I_model = simulate_with_cache(params, Iapp)
        fm = extract_features(t_model, V_model)

        total_loss += loss_stage1_single_trace(V_model, V_data, fm, fd)
    return total_loss

# ============================
# Stage 1：GA 粗搜索
# ============================
def run_ga_stage1(dataset, generations=80, pop_size=20):

    population = []
    for _ in range(pop_size):
        population.append({
            "Bt":  Bt0  + random.uniform(-20, 20),
            "gSK": gSK0 + random.uniform(-5, 5),
            "ksk": ksk0 + random.uniform(-0.5, 0.5)
        })

    best_losses = []

    for gen in range(generations):
        scored = [(compute_total_loss_stage1(ind, dataset), ind) for ind in population]
        scored.sort(key=lambda x: x[0])
        best_loss, best_ind = scored[0]
        best_losses.append(best_loss)

        print(f"[GA] Gen {gen}, best loss = {best_loss:.4f}, best params = {best_ind}")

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

    plt.figure()
    plt.plot(best_losses)
    plt.xlabel("Generation")
    plt.ylabel("Best Loss (Stage 1)")
    plt.title("GA Training Curve (Stage 1)")
    plt.show()

    # 返回前若干个个体给 Stage 2
    scored.sort(key=lambda x: x[0])
    top_inds = [ind for loss, ind in scored[:8]]
    best_loss, best_ind = scored[0]
    print("[GA] Stage 1 best:", best_loss, best_ind)
    return top_inds, (best_loss, best_ind)

# ============================
# Stage 2：局部优化用的 loss（波形主导）
# ============================
def loss_stage2(params_vec, dataset):
    Bt, gSK, ksk = params_vec
    params = {"Bt": Bt, "gSK": gSK, "ksk": ksk}

    total = 0
    for Iapp, data in dataset.items():
        t_data, V_data = data["t"], data["V"]
        fd = extract_features(t_data, V_data)

        t_model, V_model, I_model = simulate_with_cache(params, Iapp)
        fm = extract_features(t_model, V_model)

        min_len = min(len(V_model), len(V_data))
        V_model = V_model[:min_len]
        V_data  = V_data[:min_len]

        wave_loss = np.mean((V_model - V_data)**2)
        mode_soft = 0.5 * abs(fm["spike_count"] - fd["spike_count"])

        total += wave_loss + mode_soft
    return total

# ============================
# Stage 2：Nelder–Mead 精细拟合
# ============================
def run_local_stage2(top_inds, dataset):
    best_val = np.inf
    best_params = None

    for i, ind in enumerate(top_inds):
        x0 = np.array([ind["Bt"], ind["gSK"], ind["ksk"]])
        print(f"[Local] Start from GA candidate {i}: {x0}")

        res = minimize(
            loss_stage2,
            x0,
            args=(dataset,),
            method="Nelder-Mead",
            options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-4, "disp": False}
        )

        print(f"[Local] Candidate {i} done, loss = {res.fun:.4f}, params = {res.x}")

        if res.fun < best_val:
            best_val = res.fun
            best_params = res.x

    best_params_dict = {"Bt": best_params[0], "gSK": best_params[1], "ksk": best_params[2]}
    print("[Local] Stage 2 best:", best_val, best_params_dict)
    return best_val, best_params_dict

# ============================
# 两阶段总 pipeline
# ============================
def two_stage_fit(dataset):
    top_inds, (ga_best_loss, ga_best_params) = run_ga_stage1(dataset)
    local_best_loss, local_best_params = run_local_stage2(top_inds, dataset)

    print("\n========== SUMMARY ==========")
    print("Stage 1 (GA)   best loss:", ga_best_loss)
    print("Stage 1 (GA)   best params:", ga_best_params)
    print("Stage 2 (Local) best loss:", local_best_loss)
    print("Stage 2 (Local) best params:", local_best_params)
    print("================================\n")

    return (ga_best_loss, ga_best_params), (local_best_loss, local_best_params)

# ============================
# 读取数据并运行两阶段优化
# ============================
if __name__ == "__main__":
    dataset = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
    filtered_dataset = {200: dataset[200]}
    print("用于训练的电流点：", filtered_dataset.keys())

    (ga_loss, ga_params), (local_loss, local_params) = two_stage_fit(filtered_dataset)
