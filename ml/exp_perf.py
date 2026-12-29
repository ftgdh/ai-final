"""必做 4: 推荐接口性能优化 — 优化前后 P95 耗时分解。

用法: python ml/exp_perf.py
产物: reports/perf.json/.md, reports/figures/perf_p95.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import llm_client
import service as SV

C.setup_fonts()

USERS = [f"u{i:04d}" for i in range(1, 101)]
ROUNDS = 8
K = 20


def summarize(rec):
    st = rec.stats()
    return st


def main():
    llm = llm_client.LLMClient()
    svc = SV.RecService("data")

    # --- 优化前: 每请求重算全矩阵 + 全量排序 + 逐条 LLM 解释 ---
    svc.perf.reset()
    for _ in range(ROUNDS):
        for u in USERS:
            svc.recommend_naive(u, K, llm=llm)
    before = summarize(svc.perf)

    # --- 优化后(冷缓存, 每次请求都真实计算) ---
    svc.perf.reset()
    for _ in range(ROUNDS):
        svc.bump_version()          # 使缓存失效, 保证测的是计算路径
        svc.cache.clear()
        for u in USERS:
            svc.recommend(u, K)
    after_cold = summarize(svc.perf)

    # --- 优化后(热缓存, 重复用户) ---
    svc.perf.reset()
    for _ in range(ROUNDS):
        for u in USERS:
            svc.recommend(u, K)
    after_warm = summarize(svc.perf)

    # --- k=50 场景(放大排序/理由生成成本) ---
    svc.perf.reset()
    for _ in range(2):
        for u in USERS:
            svc.recommend_naive(u, 50, llm=llm)
    before50 = summarize(svc.perf)
    svc.perf.reset()
    for _ in range(2):
        svc.bump_version()
        svc.cache.clear()
        for u in USERS:
            svc.recommend(u, 50)
    after50 = summarize(svc.perf)

    # --- 真实 LLM 后端的估算: 每条推荐解释一次远程调用约 300 ms ---
    est_before = {"p95_total_ms": round(before["total"]["p95"] + K * 300, 1),
                  "explain_ms": K * 300}
    est_after = {"p95_total_ms": round(after_cold["total"]["p95"] + 300, 1),
                 "explain_ms": 300,
                 "reason": "理由文案按 (item, 证据) 做模板缓存, 每用户最多 1 次远程解释"}

    out = {"n_requests": ROUNDS * len(USERS), "k": K,
           "before": before, "after_cold": after_cold, "after_warm": after_warm,
           "k50_before": before50, "k50_after": after50,
           "estimate_with_real_llm": {"before": est_before, "after": est_after}}
    C.dump("perf", out)

    def row(name, st):
        return (f"| {name} | {st['total']['p50']} | {st['total']['p95']} | "
                f"{st['score']['p95']} | {st['rank']['p95']} | "
                f"{st['reason']['p95']} | {st['serialize']['p95']} | {st['cache_hit_rate']} |")

    L = ["# 推荐接口性能: 优化前后 P95 耗时分解", "",
         f"负载: {len(USERS)} 个用户 × {ROUNDS} 轮 = {ROUNDS*len(USERS)} 次请求, k={K}; "
         "单进程、无并发压测, 单位 ms。", "",
         "| 方案 | 总耗时 P50 | 总耗时 P95 | 打分 P95 | 排序 P95 | 理由生成 P95 | 序列化 P95 | 缓存命中率 |",
         "|---|---|---|---|---|---|---|---|",
         row("优化前(朴素)", before), row("优化后(冷缓存)", after_cold),
         row("优化后(热缓存)", after_warm), "",
         "## k=50 场景(100 次请求, 放大排序与理由生成成本)", "",
         "| 方案 | 总耗时 P50 | 总耗时 P95 | 打分 P95 | 排序 P95 | 理由生成 P95 | 序列化 P95 | 缓存命中率 |",
         "|---|---|---|---|---|---|---|---|",
         row("优化前(k=50)", before50), row("优化后(k=50,冷缓存)", after50), "",
         "## 阶段说明", "",
         "| 阶段 | 优化前 | 优化后 |", "|---|---|---|",
         "| 打分 | 每次请求重算 `R @ S`(320×60 矩阵乘) | 启动时预计算一次, 请求内只取一行 |",
         "| 排序 | 全量 `argsort` 后再过滤已读 | `argpartition` 取 Top-(k+已读数) 再局部排序 |",
         "| 理由生成 | 每条推荐一次 LLM 调用, 无缓存 | 贡献度分解得到证据 + (item, 证据) 模板缓存 |",
         "| 重复请求 | 无缓存 | `(user, k, version)` LRU 缓存, 发布内容时 version+1 失效 |", "",
         "## 换成真实远程 LLM 的估算(单次解释 300 ms)", "",
         "| 方案 | 每请求解释调用次数 | 估算 P95 总耗时 |", "|---|---|---|",
         f"| 优化前 | {K} | {est_before['p95_total_ms']} ms |",
         f"| 优化后 | ≤1 | {est_after['p95_total_ms']} ms |", ""]
    C.save_md("perf", L)

    phases = ["score", "rank", "reason", "serialize"]
    labels = ["打分", "排序", "理由生成", "序列化"]
    a = [before[p]["p95"] for p in phases]
    b = [after_cold[p]["p95"] for p in phases]
    x = np.arange(len(phases))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, a, 0.4, label=f"优化前 (总 P95 {before['total']['p95']} ms)",
           color="#9e9e9e")
    ax.bar(x + 0.2, b, 0.4, label=f"优化后 (总 P95 {after_cold['total']['p95']} ms)",
           color="#2f6feb")
    ax.set_xticks(x, labels)
    ax.set_ylabel("P95 耗时 (ms)")
    ax.set_title("推荐接口 P95 耗时分解(200 次请求)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{C.FIG_DIR}/perf_p95.png", dpi=150)
    print(json.dumps({"before_p95": before["total"]["p95"],
                      "after_cold_p95": after_cold["total"]["p95"],
                      "after_warm_p95": after_warm["total"]["p95"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
