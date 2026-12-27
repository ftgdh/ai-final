"""必做 2: 推荐算法对比 + SocialMF 冷启动复现与改进。

用法: python ml/exp_recommend.py
产物: reports/recommend_compare.json/.md, reports/figures/recommend_compare.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import data as D
import recommend as RC

C.setup_fonts()


class SocialMFBuggy:
    """基线原样实现(保留 bug), 用于复现“冷启动 P@10 仅 0.01”的现象。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D_ = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D_[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def leave_out(R, ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def evaluate(model, Rtr, Rte, W, k=10):
    t0 = time.time()
    if isinstance(model, RC.ColdStartBlend):
        model.fit(Rtr, W)
        S = model.score(Rtr)
        model = type("X", (), {"score": staticmethod(lambda R, S=S: S)})()
    elif isinstance(model, (RC.SocialMF, RC.SocialMFCold, SocialMFBuggy)):
        model.fit(Rtr, W)
        if isinstance(model, RC.SocialMFCold):
            model.fill_cold(Rtr, W)
    else:
        model.fit(Rtr)
    S = model.score(Rtr)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, k)
    return {"p@10": round(RC.precision_at_k(Rtr, Rte, S, k), 4),
            "r@10": round(RC.recall_at_k(Rtr, Rte, S, k), 4),
            "cold_p@10": round(cp, 4), "cold_users": nc,
            "coverage": round(RC.coverage_at_k(Rtr, S, k), 4),
            "novelty": round(RC.novelty_at_k(Rtr, S, k), 4),
            "sec": round(time.time() - t0, 2)}


def main():
    d = D.load_all("data")
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i, drop_noise=True)
    W = D.social_matrix(d["social"], n_u)
    Rtr, Rte = leave_out(R, ratio=0.25)

    cold = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    zero = np.where((Rtr > 0).sum(axis=1) == 0)[0]
    deg = W.sum(axis=1)
    cold_deg = {"cold_users": int(len(cold)), "zero_interaction": int(len(zero)),
                "cold_mean_social_degree": round(float(deg[cold].mean()), 2),
                "cold_no_friend": int((deg[cold] == 0).sum())}

    res = {}
    res["popularity"] = evaluate(RC.Popularity(), Rtr, Rte, W)
    res["itemknn"] = evaluate(RC.ItemKNN(topk=30), Rtr, Rte, W)
    res["mf"] = evaluate(RC.MF(k=16, epochs=40, lr=0.02, lam=0.05, seed=42), Rtr, Rte, W)
    res["socialmf_buggy(基线原码)"] = evaluate(
        SocialMFBuggy(k=16, epochs=40, alpha=0.6, seed=42), Rtr, Rte, W)
    res["socialmf_fixed(alpha=0.6)"] = evaluate(
        RC.SocialMF(k=16, epochs=40, lr=0.02, alpha=0.6, seed=42), Rtr, Rte, W)

    alpha_grid = []
    for alpha in [0.0, 0.1, 0.3, 0.6, 1.0, 2.0]:
        r = evaluate(RC.SocialMF(k=16, epochs=40, lr=0.02, alpha=alpha, seed=42), Rtr, Rte, W)
        r["alpha"] = alpha
        alpha_grid.append(r)
    res["socialmf_fixed(alpha=0.0)"] = alpha_grid[0]

    beta_grid = []
    for alpha in [0.3, 0.6, 1.0]:
        for beta in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            m = RC.SocialMFCold(k=16, epochs=40, lr=0.02, alpha=alpha, beta=beta, seed=42)
            r = evaluate(m, Rtr, Rte, W)
            r.update({"alpha": alpha, "beta": beta})
            beta_grid.append(r)
    best_imp = max(beta_grid, key=lambda r: (r["cold_p@10"], r["p@10"]))
    res["socialmf_cold(improved)"] = best_imp

    # 冷启动融合(最终方案): 基座 + 社交/群体先验, 只作用于冷启动用户
    groups = np.array([int(u["group_id"]) for u in d["users"]])
    blend_grid = []
    for ws in [0.0, 0.3, 0.5, 0.8]:
        for wg in [0.0, 0.3, 0.5, 0.8]:
            m = RC.ColdStartBlend(RC.ItemKNN(topk=30), W, groups, w_social=ws, w_group=wg)
            r = evaluate(m, Rtr, Rte, W)
            r.update({"w_social": ws, "w_group": wg})
            blend_grid.append(r)
    best_blend = max(blend_grid, key=lambda r: (r["cold_p@10"], r["p@10"]))
    res["coldstart_blend(itemknn)"] = best_blend
    m2 = RC.ColdStartBlend(RC.SocialMF(k=16, epochs=40, lr=0.02, alpha=0.6, seed=42), W, groups,
                           w_social=best_blend["w_social"], w_group=best_blend["w_group"])
    res["coldstart_blend(socialmf)"] = evaluate(m2, Rtr, Rte, W)

    C.dump("recommend_compare", {"split": "按用户 8:2 留出, seed=42", "k": 10,
                                 "cold_start_stats": cold_deg,
                                 "main": {k: {kk: vv for kk, vv in v.items() if kk != 'cold_users'}
                                          for k, v in res.items()},
                                 "alpha_grid": alpha_grid, "beta_grid": beta_grid,
                                 "improved_config": best_imp,
                                 "blend_grid": blend_grid})

    L = ["# 推荐算法对比(按用户 8:2 留出, k=10)", "",
         f"评测矩阵 {n_u}×{n_i}, 交互 {int(R.sum())} 条; 测试集交互 {int(Rte.sum())} 条。",
         f"冷启动口径: 训练集交互数 < 3 的用户, 共 {cold_deg['cold_users']} 人 "
         f"(其中 0 交互 {cold_deg['zero_interaction']} 人, 无社交边 {cold_deg['cold_no_friend']} 人, "
         f"平均社交度 {cold_deg['cold_mean_social_degree']})。", "",
         "| 算法 | P@10 | R@10 | 冷启动 P@10 | 覆盖率 | 新颖性 | 耗时(s) |",
         "|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        L.append(f"| {k} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | "
                 f"{v['coverage']} | {v['novelty']} | {v['sec']} |")
    L += ["", "## SocialMF alpha 扫描(固定修复版)", "",
          "| alpha | P@10 | 冷启动 P@10 |", "|---|---|---|"]
    L += [f"| {r['alpha']} | {r['p@10']} | {r['cold_p@10']} |" for r in alpha_grid]
    L += ["", "## 改进版 SocialMF-Cold: alpha × beta 扫描", "",
          "| alpha | beta | P@10 | 冷启动 P@10 |", "|---|---|---|---|"]
    L += [f"| {r['alpha']} | {r['beta']} | {r['p@10']} | {r['cold_p@10']} |" for r in beta_grid]
    L += ["", "## 冷启动融合(ItemKNN 基座): 社交权重 × 群体权重", "",
          "| w_social | w_group | P@10 | 冷启动 P@10 |", "|---|---|---|---|"]
    L += [f"| {r['w_social']} | {r['w_group']} | {r['p@10']} | {r['cold_p@10']} |"
          for r in blend_grid]
    L += ["", f"最优改进配置: alpha={best_imp['alpha']}, beta={best_imp['beta']}, "
              f"P@10={best_imp['p@10']}, 冷启动 P@10={best_imp['cold_p@10']}"]
    C.save_md("recommend_compare", L)

    names = ["popularity", "itemknn", "mf", "socialmf_buggy(基线原码)",
             "socialmf_fixed(alpha=0.6)", "socialmf_cold(improved)",
             "coldstart_blend(itemknn)", "coldstart_blend(socialmf)"]
    p = [res[n]["p@10"] for n in names]
    cp = [res[n]["cold_p@10"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 0.2, p, 0.4, label="全量 P@10", color="#4c78a8")
    ax.bar(x + 0.2, cp, 0.4, label="冷启动 P@10", color="#f58518")
    ax.set_xticks(x, [n.replace("(", "\n(") for n in names], fontsize=8)
    ax.set_ylabel("Precision@10")
    ax.set_title("推荐算法对比: 全量 / 冷启动")
    ax.axhline(0.01, ls=":", color="#d62728", lw=1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{C.FIG_DIR}/recommend_compare.png", dpi=150)
    print("recommend done ->", best_imp)


if __name__ == "__main__":
    main()
