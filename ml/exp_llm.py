"""必做 3: 大模型审核模块改造后的评测与降级/重试验证。

用法: python ml/exp_llm.py [--n 200]
产物: reports/llm_eval.json/.md, reports/figures/llm_confusion.png
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import data as D
import llm_client as L

C.setup_fonts()


def baseline_evidence(text, label):
    """基线原实现, 只截前 12 字, 与“命中关键词所在的连续片段”注释不符。"""
    return "" if label == "normal" else text[:12]


def keyword_of(text, label):
    hit = L._hit_span(text, label)
    return hit[2] if hit else ""


class BrokenBackend(L.LLMClient):
    """模拟模型返回非法 JSON, 用于验证重试链路。"""

    def __init__(self):
        super().__init__(backend="mock")
        self.n = 0

    def chat(self, messages, **kw):
        self.n += 1
        return "抱歉, 我无法完成该请求。" if self.n < 2 else super().chat(messages, **kw)


class DeadBackend(L.LLMClient):
    """模拟后端不可达(无网络/无 GPU), 用于验证离线降级。"""

    def __init__(self):
        super().__init__(backend="local", base_url="http://127.0.0.1:9/v1")

    def chat(self, messages, **kw):
        self.calls += 1
        self.degraded = True
        self.last_error = "ConnectionRefusedError: 模拟断网"
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    d = D.load_all("data")
    texts = d["texts"][:a.n]
    cli = L.LLMClient()                       # 默认 mock, 离线可跑; 换后端只改环境变量
    labels = sorted({t["label"] for t in texts})

    t0 = time.perf_counter()
    preds = [cli.moderate(t["text"]) for t in texts]
    total_ms = (time.perf_counter() - t0) * 1000

    y = np.array([t["label"] for t in texts])
    p = np.array([r["label"] for r in preds])
    mt = C.metrics(y, p)

    non_normal = [r for r in preds if r["label"] != "normal"]
    sub = sum(r["evidence_verified"] for r in non_normal)
    kw_ok = sum(1 for r, t in zip(preds, texts)
                if r["evidence"] and keyword_of(t["text"], r["label"])
                and keyword_of(t["text"], r["label"]) in r["evidence"])
    base_kw = sum(1 for t in texts
                  if baseline_evidence(t["text"], t["label"])
                  and keyword_of(t["text"], t["label"])
                  and keyword_of(t["text"], t["label"]) in baseline_evidence(t["text"], t["label"]))
    base_nonempty = sum(1 for t in texts if baseline_evidence(t["text"], t["label"]))

    # 降级 / 重试链路验证
    broken = BrokenBackend()
    r1 = broken.moderate("专业代写，第三章课后题包过")
    dead = DeadBackend()
    r2 = dead.moderate("宿舍 3 栋 402 钥匙我配了一把，随便进")
    # 缓存命中验证
    t1 = time.perf_counter()
    cli.moderate(texts[0]["text"])
    cache_ms = (time.perf_counter() - t1) * 1000

    out = {
        "n_texts": len(texts), "backend": cli.backend, "model": cli.model,
        "accuracy": mt["accuracy"], "macro_f1": mt["macro_f1"],
        "per_class": C.per_class_report(y, p, labels),
        "evidence_substring_rate": f"{sub}/{len(non_normal)}",
        "evidence_keyword_hit_rate": f"{kw_ok}/{len(non_normal)}",
        "baseline_evidence_keyword_hit_rate": f"{base_kw}/{len(non_normal)}",
        "baseline_evidence_nonempty": f"{base_nonempty}/{len(texts)}",
        "avg_evidence_len": round(float(np.mean([len(r["evidence"]) for r in preds])), 2),
        "avg_latency_ms": round(total_ms / max(1, cli.stats["miss"]), 3),
        "total_sec": round(total_ms / 1000, 2),
        "degraded_count": sum(r["degraded"] for r in preds),
        "retry_used": sum(r["attempts"] > 1 for r in preds),
        "fallback_test_broken": r1,
        "fallback_test_deadnet": r2,
        "cache_hit_latency_ms": round(cache_ms, 4),
        "cache_stats": cli.stats,
        "confusion": {f"{a}->{b}": int(((y == a) & (p == b)).sum())
                      for a in labels for b in labels},
    }
    C.dump("llm_eval", out)

    L_ = ["# 大模型审核模块(改造后)评测", "",
          f"- 后端: {cli.backend} / {cli.model}; 评测 {len(texts)} 条",
          f"- Accuracy **{mt['accuracy']}**, Macro-F1 **{mt['macro_f1']}**, "
          f"{len(texts)} 条总耗时 {out['total_sec']}s (单条 {out['avg_latency_ms']} ms)",
          f"- 非 normal 预测 {len(non_normal)} 条, 证据可在原文回溯: **{sub}/{len(non_normal)}**"
          " (evidence 均为原文子串, span 由 `text.find` 反查)",
          f"- 证据包含触发关键词: **{kw_ok}/{len(non_normal)}**; 基线同口径仅 "
          f"**{base_kw}/{len(non_normal)}** (基线 evidence 非空条数 {base_nonempty}/{len(texts)}, "
          "其 evidence 一律是原文前 12 字, 与命中词无关)",
          f"- 平均证据长度 {out['avg_evidence_len']} 字; 触发重试 {out['retry_used']} 次; "
          f"降级 {out['degraded_count']} 次", "",
          "## 分类别指标", "", "| 类别 | Precision | Recall | F1 | 样本数 |", "|---|---|---|---|---|"]
    L_ += [f"| {r['label']} | {r['precision']} | {r['recall']} | {r['f1']} | {r['support']} |"
           for r in out["per_class"]]
    L_ += ["", "## 链路验证", "",
           "- 前 1 次返回非 JSON(模拟模型不听话):", "", "```json",
           json.dumps(r1, ensure_ascii=False, indent=2), "```",
           "- 后端完全不可达(模拟断网/无 GPU):", "", "```json",
           json.dumps(r2, ensure_ascii=False, indent=2), "```",
           f"- 命中缓存后单次耗时 {out['cache_hit_latency_ms']} ms"]
    C.save_md("llm_eval", L_)

    M = np.array([[((y == i) & (p == j)).sum() for j in range(len(labels))]
                  for i in range(len(labels))], dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(f"审核混淆矩阵 (Acc={mt['accuracy']}, F1={mt['macro_f1']})")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(M[i, j]), ha="center", va="center",
                    color="w" if M[i, j] > M.max() * 0.6 else "k")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(f"{C.FIG_DIR}/llm_confusion.png", dpi=150)
    print("llm done ->", mt, sub)


if __name__ == "__main__":
    main()
