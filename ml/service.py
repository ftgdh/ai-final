"""推荐服务层: 打分、候选过滤、可核验理由生成, 以及性能优化。

优化点(对应必做 4/5):
  1. 打分矩阵在全量交互上只算一次(启动时), 请求内不再重算 R @ S;
  2. 候选集用 argpartition 取 Top-(k+已读数) 后局部排序, 避免每个用户都全量 argsort;
  3. 结果按 (user, k, 数据版本) 做 LRU 缓存, 发布新内容时 version+1 自动失效;
  4. 理由批量生成: 用 ItemKNN 的分解式 score_ij = sum_h R_ih * S_hj 找出贡献最大的已读
     内容作为可核验证据, 同 (item, 证据) 组合只生成一次文案。
"""
import json
import time
from collections import OrderedDict, deque

import numpy as np

import data as D
import recommend as RC


class PerfRecorder:
    """记录每次请求的分阶段耗时, 输出 P50/P95 分解。"""

    def __init__(self, cap=5000):
        self.buf = deque(maxlen=cap)

    def add(self, phases, cache_hit=0):
        row = dict(phases)
        row["total"] = sum(phases.values())
        row["cache_hit"] = cache_hit
        self.buf.append(row)

    def stats(self):
        if not self.buf:
            return {"n": 0}
        keys = ["lookup", "score", "rank", "reason", "serialize", "total"]
        out = {"n": len(self.buf),
               "cache_hit_rate": round(float(np.mean([r["cache_hit"] for r in self.buf])), 4)}
        for k in keys:
            vals = np.array([r[k] for r in self.buf]) * 1000   # ms
            out[k] = {"mean": round(float(vals.mean()), 3),
                      "p50": round(float(np.percentile(vals, 50)), 3),
                      "p95": round(float(np.percentile(vals, 95)), 3)}
        return out

    def reset(self):
        self.buf.clear()


class RecService:
    def __init__(self, data_dir="data", topk=50, cache_size=2048):
        d = D.load_all(data_dir)
        self.d = d
        self.users, self.items = d["users"], d["items"]
        self.n_u, self.n_i = len(self.users), len(self.items)
        self.uid2row = {u["user_id"]: i for i, u in enumerate(self.users)}
        self.R = D.build_matrix(d["inter"], self.n_u, self.n_i)
        self.W = D.social_matrix(d["social"], self.n_u)
        self.model = RC.ItemKNN(topk=topk).fit(self.R)
        self.S = self.model.score(self.R).astype(np.float32)     # 一次性预计算
        self.Ssim = self.model.S_                                # 物品相似度
        self.friend_pop = self._friend_popularity()              # 0 交互用户兜底
        self.pop = self.R.sum(axis=0)
        self.version = 1
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.explain_cache = {}
        self.perf = PerfRecorder()

    # ---------- 内部 ----------
    def _friend_popularity(self):
        """每位用户的社交邻居交互热度, 用于 0 交互用户的兜底排序。"""
        deg = self.W.sum(axis=1)
        out = np.zeros_like(self.R)
        for i in range(self.n_u):
            if deg[i] > 0:
                out[i] = (self.W[i][:, None] * self.R).sum(axis=0) / deg[i]
        return out

    def _scores(self, i):
        return self.S[i] if (self.R[i] > 0).any() else self.friend_pop[i]

    def _candidates(self, s, i, k):
        read = self.R[i] > 0
        n_need = min(len(s), k + int(read.sum()))
        idx = np.argpartition(-s, max(0, n_need - 1))[:n_need]
        idx = idx[~read[idx]]
        return idx[np.argsort(-s[idx])][:k]

    def _reason(self, i, j):
        """可核验理由: 给出贡献最大的已读内容与相似度, 全部来自打分分解。"""
        if not (self.R[i] > 0).any():
            deg = int((self.W[i] > 0).sum())
            return (f"你还没有浏览记录; 这是你的 {deg} 位同学近期关注度最高的"
                    f"《{self.items[j]['category']}》内容", "social", [])
        contrib = self.R[i] * self.Ssim[:, j]
        top = [h for h in np.argsort(-contrib)[:2] if contrib[h] > 0]
        ev = [{"item_id": self.items[h]["item_id"], "title": self.items[h]["title"],
               "category": self.items[h]["category"],
               "similarity": round(float(self.Ssim[h, j]), 4)} for h in top]
        if not ev:
            return f"《{self.items[j]['category']}》近期热度较高", "popular", []
        head = ev[0]
        more = f", 另有 {len(ev) - 1} 条相似记录" if len(ev) > 1 else ""
        return (f"你浏览过《{head['title']}》({head['category']}), 与该内容相似度 "
                f"{head['similarity']:.2f}{more}"), "personalized", ev

    def _explain_text(self, item, reason, kind):
        key = (item["item_id"], reason)
        if key not in self.explain_cache:
            self.explain_cache[key] = (reason if kind == "personalized"
                                       else f"{reason}, 为你推荐《{item['title']}》")
        return self.explain_cache[key]

    def list_users(self, limit=50):
        return [u["user_id"] for u in self.users[:limit]]

    # ---------- 对外 ----------
    def recommend(self, user_id, k=10, _perf=True):
        t0 = time.perf_counter()
        i = self.uid2row[user_id]
        ck = (user_id, k, self.version)
        if ck in self.cache:
            self.cache.move_to_end(ck)
            row = dict(self.cache[ck])
            row["cache_hit"] = True
            t1 = time.perf_counter()
            self.perf.add({"lookup": t1 - t0, "score": 0.0, "rank": 0.0,
                           "reason": 0.0, "serialize": 0.0}, cache_hit=1)
            return row

        s = self._scores(i)
        t1 = time.perf_counter()
        idx = self._candidates(s, i, k)
        t2 = time.perf_counter()
        out = []
        for j in idx:
            item = self.items[j]
            reason, kind, ev = self._reason(i, j)
            out.append({"item_id": item["item_id"], "title": item["title"],
                        "category": item["category"], "score": round(float(s[j]), 4),
                        "reason": self._explain_text(item, reason, kind),
                        "reason_type": kind, "evidence": ev})
        t3 = time.perf_counter()
        payload = {"user_id": user_id, "k": k, "version": self.version,
                   "items": out, "cache_hit": False}
        payload["latency_ms"] = round((t3 - t0) * 1000, 2)
        json.dumps(payload, ensure_ascii=False)
        t4 = time.perf_counter()
        self.cache[ck] = payload
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        if _perf:
            self.perf.add({"lookup": 0.0, "score": t1 - t0, "rank": t2 - t1,
                           "reason": t3 - t2, "serialize": t4 - t3})
        payload = dict(payload)
        payload["cache_hit"] = False
        return payload

    def recommend_batch(self, user_ids, k=10):
        return {"items": {u: self.recommend(u, k) for u in user_ids}}

    # ---------- 对照: 修复后但仍"朴素"的实现(每请求重算全矩阵 + 全量排序 + 逐条解释) ----------
    def recommend_naive(self, user_id, k=10, llm=None):
        t0 = time.perf_counter()
        i = self.uid2row[user_id]
        S = self.model.score(self.R)                        # 每请求重算 n_u×n_i 矩阵
        t1 = time.perf_counter()
        order = np.argsort(S[i])[::-1]
        cand = [j for j in order if self.R[i, j] == 0][:k]  # 全量排序后再过滤
        t2 = time.perf_counter()
        out = []
        for j in cand:
            item = self.items[j]
            reason, kind, ev = self._reason(i, j)
            text = llm.explain(user_id, item["title"], reason) if llm else reason
            out.append({"item_id": item["item_id"], "title": item["title"],
                        "category": item["category"],
                        "score": round(float(S[i, j]), 4), "reason": text})
        t3 = time.perf_counter()
        payload = {"user_id": user_id, "k": k, "items": out}
        json.dumps(payload, ensure_ascii=False)
        t4 = time.perf_counter()
        self.perf.add({"lookup": 0.0, "score": t1 - t0, "rank": t2 - t1,
                       "reason": t3 - t2, "serialize": t4 - t3})
        return payload

    def bump_version(self):
        self.version += 1
