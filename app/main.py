"""校园社群大模型推荐与审核平台 — 后端服务。

启动:
    pip install fastapi uvicorn
    python app/main.py            # -> http://127.0.0.1:8000
页面:
    /            登录
    #publish     发布(审核)
    #feed        推荐流(带可核验理由)
    #audit       审核记录
    #perf        性能看板
"""
import os
import sys
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.join(BASE, "app"))

import llm_client  # noqa: E402
import service as SV  # noqa: E402

app = FastAPI(title="Campus Rec & Moderation")
SVC = SV.RecService(os.path.join(BASE, "data"))
LLM = llm_client.LLMClient()
AUDIT = []          # 内存审计日志(演示用)
START = time.time()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/users")
def users(limit: int = 30):
    out = []
    for u in SVC.users[:limit]:
        i = SVC.uid2row[u["user_id"]]
        out.append({"user_id": u["user_id"], "dept": u["dept"],
                    "group_id": int(u["group_id"]),
                    "interactions": int((SVC.R[i] > 0).sum())})
    return {"users": out}


@app.post("/api/login")
def login(body: dict):
    uid = (body.get("user_id") or "").strip()
    if uid not in SVC.uid2row:
        raise HTTPException(404, "user not found")
    u = SVC.users[SVC.uid2row[uid]]
    return {"user_id": uid, "dept": u["dept"], "group_id": int(u["group_id"]),
            "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先审核, 通过才进入推荐池。返回结构化审核结果(含原文证据)。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > 500:
        raise HTTPException(400, "text too long")
    res = LLM.moderate(text)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text, **res}
    AUDIT.append(rec)
    published = res["label"] == "normal" and not res["degraded"]
    if published:
        SVC.bump_version()          # 内容池变化 → 推荐缓存失效
    return {"audit": res, "published": published,
            "reason": "审核通过, 已进入推荐池" if published else
                      ("审核不通过: " + res["label"])}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = Query(10, ge=1, le=100)):
    if user_id not in SVC.uid2row:
        raise HTTPException(404, "user not found")
    return SVC.recommend(user_id, k)


@app.get("/api/recommend/batch")
def recommend_batch(user_ids: str, k: int = 10):
    ids = [x.strip() for x in user_ids.split(",") if x.strip()]
    bad = [x for x in ids if x not in SVC.uid2row]
    if bad:
        raise HTTPException(404, f"unknown users: {bad[:3]}")
    t0 = time.perf_counter()
    out = SVC.recommend_batch(ids, k)
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


@app.get("/api/audit")
def audit(limit: int = 20):
    return {"total": len(AUDIT), "items": AUDIT[-limit:][::-1]}


@app.get("/api/stats")
def stats():
    return {"users": SVC.n_u, "items": SVC.n_i,
            "interactions": int(SVC.R.sum()), "social_edges": int((SVC.W > 0).sum() / 2),
            "llm_backend": LLM.backend, "llm_model": LLM.model,
            "llm_calls": LLM.calls, "llm_cache": LLM.stats,
            "cache_size": len(SVC.cache), "version": SVC.version,
            "uptime_sec": round(time.time() - START, 1)}


@app.get("/api/perf")
def perf():
    st = SVC.perf.stats()
    if st.get("n", 0) == 0:
        return {"n": 0, "message": "暂无请求, 先访问 /api/recommend"}
    return st


@app.get("/api/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
