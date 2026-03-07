import numpy as np
import matplotlib.pyplot as plt
import pywt
from sklearn.decomposition import PCA

# ============================
# 小波特征（DWT）
# ============================
def fast_wavelet_features(V, wavelet='db4', level=4):
    coeffs = pywt.wavedec(V, wavelet, level=level)
    cA, cD4, cD3, cD2, cD1 = coeffs

    HF_E = np.sum(cD1**2)
    MF_E = np.sum(cD2**2) + np.sum(cD3**2)
    LF_E = np.sum(cD4**2)

    HF_slope = np.polyfit(np.arange(len(cD1)), np.abs(cD1), 1)[0]
    HF_centroid = (np.arange(len(cD1)) * np.abs(cD1)).sum() / (np.abs(cD1).sum() + 1e-8)

    return np.array([HF_E, MF_E, LF_E, HF_slope, HF_centroid])


# ============================
# 加载数据
# ============================
dataset_cci = np.load("PVIN_cci_step.npy", allow_pickle=True).item()
dataset_naive = np.load("PVIN_naive_step.npy", allow_pickle=True).item()

# 你可以选择多个电流点，这里示例 100, 150, 200, 250 pA
Iapps = [50, 100, 150, 200]

features = []
labels = []

for I in Iapps:
    t1, V1 = dataset_cci[I]["t"], dataset_cci[I]["V"]
    t2, V2 = dataset_naive[I]["t"], dataset_naive[I]["V"]

    f1 = fast_wavelet_features(V1)
    f2 = fast_wavelet_features(V2)

    features.append(f1)
    labels.append("CCI")

    features.append(f2)
    labels.append("Naive")

features = np.array(features)

# ============================
# PCA
# ============================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(features)

# ============================
# 绘图
# ============================
plt.figure(figsize=(8,6))

for label in ["CCI", "Naive"]:
    idx = [i for i, l in enumerate(labels) if l == label]
    plt.scatter(X_pca[idx, 0], X_pca[idx, 1], label=label, s=80)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA of Wavelet Features (CCI vs Naive)")
plt.legend()
plt.grid(True)

# 假设 features 是你的小波特征矩阵 (N, 5)
# 假设 labels 是 ["CCI", "Naive", ...]
# 假设你已经跑过 PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(features)

# 特征名称
feature_names = ["HF_E", "MF_E", "LF_E", "HF_slope", "HF_centroid"]

# 载荷矩阵 (5 x 2)
loadings = pca.components_.T

# 绘图
plt.figure(figsize=(8,6))
x = np.arange(len(feature_names))
width = 0.35

plt.bar(x - width/2, loadings[:,0], width, label="PC1")
plt.bar(x + width/2, loadings[:,1], width, label="PC2")

plt.xticks(x, feature_names, rotation=45)
plt.ylabel("Loadings")
plt.title("PCA Loadings (Feature Contributions)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

