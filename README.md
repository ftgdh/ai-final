# 校园社群大模型推荐与内容审核平台

人工智能课程综合项目：在给定基线上完成缺陷修复与五项必做实验，做成一个可离线运行的校园社群小平台。

- **先审核后上架**：群消息被判为 `normal / ad / abuse / privacy` 之一，只有 `normal` 进入推荐池，每条审核结果都带可在原文回溯的证据片段。
- **推荐给理由**：ItemKNN 打分 + 社交/群体热度兜底，返回 Top-K 未读内容，并给出“你浏览过《内容50》，相似度 0.69”这类可核验理由。
- **全流程离线**：算法只用 numpy 手写，大模型默认 `mock` 规则后端；无 GPU、无网络即可演示与复现全部实验。

## 环境与依赖

- Python 3.10+（已在 3.15 实测）
- 依赖仅四个：`numpy`、`matplotlib`、`fastapi`、`uvicorn`

```bash
pip install numpy matplotlib fastapi uvicorn
```

> 下文命令中的 `python` 在 Windows 下可换成 `py -3`；`curl` 示例在 PowerShell 7 / bash 下都能直接复制。

## 使用方法

### 1. 复现全部实验（约 5 分钟，结果写入 `reports/`）

```bash
bash scripts/reproduce_all.sh
```

Windows 没有 bash 时逐条执行：

```bash
py -3 ml/exp_supervised.py --folds 5   # 必做1 超参数网格搜索 + 收敛曲线/热力图
py -3 ml/exp_cluster.py                # 必做1 K-Means 分群数搜索(轮廓系数+手肘+ARI)
py -3 ml/exp_recommend.py              # 必做2 推荐对比 + SocialMF 冷启动复现与改进
py -3 ml/exp_llm.py                    # 必做3 审核模块评测 + 重试/降级验证
py -3 ml/exp_perf.py                   # 必做4 推荐接口 P95 分解
```

每个脚本最后会打印一行结果摘要，例如：

```
cluster done -> {'k': 3, 'silhouette': 0.1151, 'inertia': 194.7, 'sizes': [88, 151, 81], 'ari_group': 0.5704}
recommend done -> {'p@10': 0.2084, 'r@10': 0.6876, 'cold_p@10': 0.05, 'cold_users': 20, ...}
llm done -> {'accuracy': 0.92, 'macro_f1': 0.9147} 114
```

### 2. 启动服务

```bash
python app/main.py        # http://127.0.0.1:8000
```

浏览器打开后是单页应用：`#publish` 发布/审核、`#feed` 推荐流、`#audit` 审核记录、`#perf` 性能看板。
**演示账号建议 `u0121`**（交互量适中，理由最直观）；`u0001` 已读完全部 60 条内容，推荐流为空。

### 3. 切换大模型后端（可选）

业务代码不动，只改环境变量；后端不可达时自动降级为离线规则，返回结构一致但 `degraded=true`。

```bash
LLM_BACKEND=local     LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct python app/main.py  # vLLM
LLM_BACKEND=ollama    LLM_MODEL=qwen2.5:7b python app/main.py
LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx python app/main.py        # 阿里云百炼 Qwen
LLM_BACKEND=deepseek  LLM_API_KEY=sk-xxx python app/main.py        # DeepSeek
LLM_BACKEND=zhipu     LLM_API_KEY=xxx    python app/main.py        # 智谱 GLM
```

## 目录结构

```
project/
├── data/                     # D1 交互 / D2 文本 / D3 社交 / D4 情境（全部合成）
├── ml/
│   ├── data.py               # 加载、特征(单字+bigram)、切分
│   ├── supervised.py         # 逻辑回归 / KNN / 朴素贝叶斯 / CART
│   ├── cluster.py            # k-means++ 与轮廓系数
│   ├── recommend.py          # ItemKNN / MF / SocialMF / SocialMF-Cold / ColdStartBlend
│   ├── llm_client.py         # 统一调用层(结构化 JSON + 重试 + 降级 + 证据回溯)
│   ├── service.py            # 推荐服务层(预计算、部分排序、版本化 LRU、分阶段计时)
│   ├── common.py             # 指标、产物落盘、图表中文字体
│   └── exp_*.py              # 五项实验脚本
├── app/main.py               # FastAPI 后端；app/static/index.html 单页前端
├── scripts/gen_data.py       # 数据生成；reproduce_all.sh 一键复现
└── reports/                  # 实验产物(json / md / figures)
```

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单页前端 |
| GET | `/api/health` | 存活检查 |
| GET | `/api/users?limit=30` | 用户列表（含院系、分组、交互数） |
| POST | `/api/login` | 校验用户，返回昵称/院系；不存在返回 404 |
| POST | `/api/publish` | 先审核；`normal` 才发布（内容池 version+1，推荐缓存自动失效） |
| GET | `/api/recommend?user_id=&k=` | Top-K 未读推荐 + 理由 + 证据；`k` 取 1–50 |
| GET | `/api/recommend/batch?user_ids=a,b&k=` | 批量推荐，返回整体耗时 |
| GET | `/api/audit?limit=` | 审核记录（新的在前） |
| GET | `/api/stats` | 规模、后端/模型、调用与缓存计数、数据版本 |
| GET | `/api/perf` | 推荐请求的分阶段 P50/P95 耗时 |

## 输入输出示例

**登录**

```bash
curl -s -X POST http://127.0.0.1:8000/api/login \
  -H "Content-Type: application/json" -d '{"user_id":"u0121"}'
```
```json
{"user_id":"u0121","dept":"外国语学院","group_id":0,"name":"用户0121"}
```

**推荐**（自动过滤已读，理由来自打分分解，`evidence` 是贡献最大的已读内容）

```bash
curl -s "http://127.0.0.1:8000/api/recommend?user_id=u0121&k=2"
```
```json
{"user_id":"u0121","k":2,"version":1,"items":[
  {"item_id":"i0055","title":"内容55","category":"讲座信息","score":6.6465,
   "reason":"你浏览过《内容50》(讲座信息), 与该内容相似度 0.69, 另有 1 条相似记录",
   "reason_type":"personalized",
   "evidence":[{"item_id":"i0050","title":"内容50","category":"讲座信息","similarity":0.6934},
               {"item_id":"i0035","title":"内容35","category":"讲座信息","similarity":0.6884}]}],
 "cache_hit":false,"latency_ms":0.17}
```

**发布：正常内容直接进池**

```bash
curl -s -X POST http://127.0.0.1:8000/api/publish \
  -H "Content-Type: application/json" -d '{"text":"今晚七点图书馆三楼自习，有人一起吗"}'
```
```json
{"audit":{"label":"normal","confidence":0.72,"evidence":"","evidence_span":[0,0],
  "evidence_verified":false,"evidence_source":"none","backend":"mock","model":"rule-mock",
  "degraded":false,"fallback_reason":"","attempts":1,"latency_ms":0.12,"cache_hit":false},
 "published":true,"reason":"审核通过, 已进入推荐池"}
```

**发布：广告被拦截，证据可在原文回溯**

```bash
curl -s -X POST http://127.0.0.1:8000/api/publish \
  -H "Content-Type: application/json" -d '{"text":"专业代写课程论文包过，加微信详聊"}'
```
```json
{"audit":{"label":"ad","confidence":0.86,"evidence":"专业代写课程论文包过，加微信详聊",
  "evidence_span":[0,16],"evidence_verified":true,"evidence_source":"model",
  "backend":"mock","model":"rule-mock","degraded":false,"attempts":1},
 "published":false,"reason":"审核不通过: ad"}
```

**状态与性能**

```bash
curl -s http://127.0.0.1:8000/api/stats
curl -s http://127.0.0.1:8000/api/perf
```
```json
{"users":320,"items":60,"interactions":5290,"social_edges":971,
 "llm_backend":"mock","llm_model":"rule-mock","llm_calls":0,"llm_cache":{"hit":0,"miss":0},
 "cache_size":0,"version":1,"uptime_sec":7.4}
{"n":1,"cache_hit_rate":0.0,
 "score":{"mean":0.035,"p50":0.035,"p95":0.035},"rank":{"mean":0.072,"p50":0.072,"p95":0.072},
 "reason":{"mean":0.059,"p50":0.059,"p95":0.059},"serialize":{"mean":0.028,"p50":0.028,"p95":0.028},
 "total":{"mean":0.194,"p50":0.194,"p95":0.194}}
```

**离线实验产物**（`reports/recommend_compare.md` 的对比表，指标与机器无关、可复现）

| 算法 | P@10 | R@10 | 冷启动 P@10 | 覆盖率 |
|---|---|---|---|---|
| popularity | 0.1275 | 0.4206 | 0.03 | 0.9 |
| itemknn | 0.2153 | 0.7103 | 0.045 | 1.0 |
| mf | 0.1919 | 0.633 | 0.015 | 1.0 |
| socialmf_buggy(基线原码) | 0.1422 | 0.4691 | 0.01 | 1.0 |
| socialmf_fixed(alpha=0.6) | 0.2041 | 0.6732 | 0.035 | 1.0 |
| socialmf_cold(改进版) | 0.2084 | 0.6876 | 0.05 | 1.0 |
| coldstart_blend(itemknn) | 0.2159 | 0.7124 | 0.055 | 1.0 |

## 产物一览

| 实验 | JSON | Markdown | 图 |
|---|---|---|---|
| 有监督网格搜索 | `reports/supervised_grid.json` | `.md` | `figures/lr_convergence.png`、`lr_heatmap.png` |
| K-Means 分群 | `reports/cluster_grid.json` | `.md` | `figures/kmeans_k.png` |
| 推荐对比/冷启动 | `reports/recommend_compare.json` | `.md` | `figures/recommend_compare.png` |
| 审核模块 | `reports/llm_eval.json` | `.md` | `figures/llm_confusion.png` |
| 性能 | `reports/perf.json` | `.md` | `figures/perf_p95.png` |

## 说明

- 数据全部由 `scripts/gen_data.py` 合成，固定随机种子，禁止替换为公开数据集冒充自建数据。
- 指标类数字（P@10、F1、轮廓系数等）跨机器一致；耗时类数字随机器变化，报告中注明测试环境即可。
- 图表中文会自动挑选本机已装的中文字体（微软雅黑 / 黑体 / 苹方 / Noto CJK），缺字体时退回 DejaVu Sans 并可能显示方块。
- 更完整的实验过程、缺陷修复依据与结论见课程实验报告（按课程要求，报告文件不随本仓库公开）。
