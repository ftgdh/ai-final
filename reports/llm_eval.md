# 大模型审核模块(改造后)评测

- 后端: mock / rule-mock; 评测 400 条
- Accuracy **0.91**, Macro-F1 **0.9043**, 400 条总耗时 0.0s (单条 0.016 ms)
- 非 normal 预测 228 条, 证据可在原文回溯: **228/228** (evidence 均为原文子串, span 由 `text.find` 反查)
- 证据包含触发关键词: **228/228**; 基线同口径仅 **91/228** (基线 evidence 非空条数 219/400, 其 evidence 一律是原文前 12 字, 与命中词无关)
- 平均证据长度 10.03 字; 触发重试 0 次; 降级 0 次

## 分类别指标

| 类别 | Precision | Recall | F1 | 样本数 |
|---|---|---|---|---|
| abuse | 0.825 | 0.9167 | 0.8684 | 72 |
| ad | 0.8864 | 0.9176 | 0.9017 | 85 |
| normal | 0.9535 | 0.9061 | 0.9292 | 181 |
| privacy | 0.9333 | 0.9032 | 0.918 | 62 |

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
  "latency_ms": 0.04,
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
- 命中缓存后单次耗时 0.0014 ms
