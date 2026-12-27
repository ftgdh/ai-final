# 大模型审核模块(改造后)评测

- 后端: mock / rule-mock; 评测 200 条
- Accuracy **0.92**, Macro-F1 **0.9147**, 200 条总耗时 0.0s (单条 0.033 ms)
- 非 normal 预测 114 条, 证据可在原文回溯: **114/114** (evidence 均为原文子串, span 由 `text.find` 反查)
- 证据包含触发关键词: **114/114**; 基线同口径仅 **44/114** (基线 evidence 非空条数 107/200, 其 evidence 一律是原文前 12 字, 与命中词无关)
- 平均证据长度 9.75 字; 触发重试 0 次; 降级 0 次

## 分类别指标

| 类别 | Precision | Recall | F1 | 样本数 |
|---|---|---|---|---|
| abuse | 0.8333 | 0.9459 | 0.8861 | 37 |
| ad | 0.8913 | 0.9318 | 0.9111 | 44 |
| normal | 0.9767 | 0.9032 | 0.9385 | 93 |
| privacy | 0.9231 | 0.9231 | 0.9231 | 26 |

## 链路验证

- 前 1 次返回非 JSON(模拟模型不听话):

```json
{
  "label": "ad",
  "confidence": 0.86,
  "evidence": "专业代写，第三章课后题包过",
  "evidence_span": [
    0,
    13
  ],
  "evidence_verified": true,
  "evidence_source": "model",
  "backend": "mock",
  "model": "rule-mock",
  "degraded": false,
  "fallback_reason": "",
  "attempts": 2,
  "latency_ms": 0.06,
  "cache_hit": false
}
```
- 后端完全不可达(模拟断网/无 GPU):

```json
{
  "label": "privacy",
  "confidence": 0.86,
  "evidence": "宿舍 3 栋 402 钥匙我配了一把，随便进",
  "evidence_span": [
    0,
    22
  ],
  "evidence_verified": true,
  "evidence_source": "fallback",
  "backend": "local",
  "model": "Qwen2.5-7B-Instruct",
  "degraded": true,
  "fallback_reason": "后端不可用(ConnectionRefusedError: 模拟断网)",
  "attempts": 1,
  "latency_ms": 0.01,
  "cache_hit": false
}
```
- 命中缓存后单次耗时 0.0052 ms
