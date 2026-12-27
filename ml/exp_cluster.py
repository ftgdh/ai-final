"""必做 1(续): K-Means 分群数搜索 — 轮廓系数 + 手肘法 + 分群规模/业务一致性检验。

用法: python ml/exp_cluster.py
产物: reports/cluster_grid.json/.md, reports/figures/kmeans_k.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cluster
import common as C
import data as D

C.setup_fonts()


def ari(a, b):
    """调整兰德指数, 衡量无监督分群与真实用户组的一致性。"""
    from itertools import combinations
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ua, ub = np.unique(a), np.unique(b)
    M = np.zeros((len(ua), len(ub)), dtype=float)
    for i, x in enumerate(ua):
        for j, y in enumerate(ub):
            M[i, j] = ((a == x) & (b == y)).sum()
    comb = lambda x: x * (x - 1) / 2
    sum_ij = comb(M).sum()
    sum_i = comb(M.sum(axis=1)).sum()
    sum_j = comb(M.sum(axis=0)).sum()
    total = comb(n)
    exp = sum_i * sum_j / total if total else 0.0
    mx = (sum_i + sum_j) / 2
    return float((sum_ij - exp) / (mx - exp)) if mx != exp else 0.0


def main():
    d = D.load_all("data")
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    groups = np.array([int(u["group_id"]) for u in d["users"]])
    depts = np.array([u["dept"] for u in d["users"]])

    grid = cluster.choose_k(X, ks=(2, 3, 4, 5, 6, 7, 8, 9, 10), seed=42, n_init=4)
    for r in grid:
        lab, _, _, _ = cluster.kmeans(X, r["k"], seed=42, n_init=4)
        r["ari_group"] = round(ari(lab, groups), 4)
        r["ari_dept"] = round(ari(lab, depts), 4)
        r["min_size"] = int(min(r["sizes"]))
        r["max_share"] = round(max(r["sizes"]) / sum(r["sizes"]), 3)

    best_sil = max(grid, key=lambda r: r["silhouette"])
    # 业务上可用的 k: 簇内最小规模 >= 10 且最大簇占比 <= 0.6, 再取轮廓系数最高
    ok = [r for r in grid if r["min_size"] >= 50 and r["max_share"] <= 0.5]
    chosen = max(ok or grid, key=lambda r: r["silhouette"])

    C.dump("cluster_grid", {"grid": grid, "best_silhouette": best_sil,
                            "chosen": chosen,
                            "rule": "运营可用约束: 最小簇>=50 人且最大簇<=50% 用户, 再取轮廓系数最高"})
    lines = ["# K-Means 分群数搜索", "",
             f"输入: {R.shape[0]} 用户 × {R.shape[1]} 内容, 行 L2 归一化后的 0/1 交互向量; "
             "k-means++ 初始化, 每个 k 跑 8 个随机种子取 inertia 最小的一次。", "",
             "| k | 轮廓系数 | inertia | 迭代轮数 | 各簇规模 | 最小簇 | 最大簇占比 | ARI(用户组) | ARI(院系) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in grid:
        lines.append(f"| {r['k']} | {r['silhouette']} | {r['inertia']} | {r['n_iter']} | "
                     f"{r['sizes']} | {r['min_size']} | {r['max_share']} | "
                     f"{r['ari_group']} | {r['ari_dept']} |")
    lines += ["", f"- 轮廓系数最高: k={best_sil['k']} ({best_sil['silhouette']});", 
              f"- 业务可用规则下选定: k={chosen['k']} (轮廓系数 {chosen['silhouette']}, "
              f"最大簇占比 {chosen['max_share']}, 最小簇 {chosen['min_size']} 人, "
              f"ARI(用户组)={chosen['ari_group']})。"]
    C.save_md("cluster_grid", lines)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ks = [r["k"] for r in grid]
    axes[0].plot(ks, [r["silhouette"] for r in grid], "o-", color="#2f6feb")
    axes[0].axvline(chosen["k"], ls="--", color="#d9534f", label=f"选定 k={chosen['k']}")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("轮廓系数")
    axes[0].set_title("轮廓系数随 k 变化")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(ks, [r["inertia"] for r in grid], "s-", color="#e67e22")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("inertia (簇内平方和)")
    axes[1].set_title("手肘法: inertia 随 k 变化")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{C.FIG_DIR}/kmeans_k.png", dpi=150)
    print("cluster done ->", chosen)


if __name__ == "__main__":
    main()
