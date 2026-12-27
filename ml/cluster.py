"""K-Means(k-means++) 与轮廓系数, 用于用户分群与分群数选择。

修复点:
  1. 原实现收敛判断写在质心更新之前: 当本轮标签不再变化时直接 break, 质心仍停留在上一轮,
     最后一轮分配的样本与质心不同步。现在先更新质心, 再判断是否收敛。
  2. 原实现用纯随机选点初始化, 空簇不做处理, 结果随 seed 波动大; 改为 k-means++ 并显式
     重定位空簇质心。
  3. choose_k 原实现对每个 k 调用了两次 kmeans(轮廓系数一次、inertia 一次), 且只跑一次
     随机初始化; 现在多随机种子取 inertia 最小的一次, 同时记录 inertia 曲线用于手肘法。
"""
import numpy as np


def _init_pp(X, k, rng):
    """k-means++ 初始化: 按到已选中心的平方距离概率采样, 缓解随机初始化退化。"""
    n = len(X)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        s = d2.sum()
        probs = np.full(n, 1.0 / n) if s <= 1e-12 else d2 / s
        centers.append(X[rng.choice(n, p=probs)])
    return np.array(centers)


def kmeans(X, k, seed=42, iters=100, n_init=5, tol=1e-8):
    """K-Means: k-means++ 初始化 + 最近质心分配 + 质心更新, 返回 (labels, C, inertia)。"""
    X = np.asarray(X, dtype=np.float64)
    best = None
    for run in range(n_init):
        rng = np.random.default_rng(seed + run)
        C = _init_pp(X, k, rng)
        labels = np.full(len(X), -1)
        hist = []
        for _ in range(iters):
            d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new = d.argmin(axis=1)
            # 质心更新(空簇重定位到离自身质心最远的样本, 避免空簇)
            for j in range(k):
                m = new == j
                if m.any():
                    C[j] = X[m].mean(axis=0)
                else:
                    far = np.argmax(d[np.arange(len(X)), new])
                    C[j] = X[far]
                    new[far] = j
            inertia = float(((X - C[new]) ** 2).sum())
            hist.append(inertia)
            if np.array_equal(new, labels) or (len(hist) > 1 and abs(hist[-2] - inertia) < tol):
                labels = new
                break
            labels = new
        inertia = float(((X - C[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels, C.copy(), inertia, hist)
    labels, C, inertia, hist = best
    return labels, C, inertia, hist


def silhouette(X, labels, sample=None, seed=0):
    """轮廓系数, 取值 [-1, 1]。sample 指定时按用户子采样估计(大数据集加速)。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    if len(set(labels.tolist())) < 2:
        return 0.0
    idx = np.arange(n)
    if sample and sample < n:
        idx = np.random.default_rng(seed).choice(n, sample, replace=False)
    D = np.sqrt(((X[idx][:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    lab = labels[idx]
    s = np.zeros(len(idx))
    uniq = np.unique(labels)
    for r, i in enumerate(idx):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            continue
        a = D[r][same].mean()
        b = min(D[r][labels == c].mean() for c in uniq if c != labels[i])
        s[r] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, n_init=5):
    """遍历候选 k, 返回 [{k, silhouette, inertia, n_iter}, ...]。"""
    out = []
    for k in ks:
        labels, C, inertia, hist = kmeans(X, k, seed=seed, n_init=n_init)
        out.append({"k": k, "silhouette": round(silhouette(X, labels), 4),
                    "inertia": round(inertia, 1), "n_iter": len(hist),
                    "sizes": np.bincount(labels, minlength=k).tolist()})
    return out
