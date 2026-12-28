"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

改造要点(对应任务书 3.1 第 3 条):
  1. 审核输出统一为可回溯的结构化 JSON: label / confidence / evidence /
     evidence_span / evidence_verified / backend / degraded / attempts。
  2. 解析失败重试: 最多 max_retries 次, 每次把“上次输出为何不合法”回灌给模型;
     仍失败则转离线规则降级(degraded=true, fallback_reason 说明原因), 保证接口永不 500。
  3. 证据抽取修复: 原实现 `return text[:12]` 直接截前 12 字, 与“命中关键词所在的连续片段”
     的注释完全不符(基线只 96/200 可回溯)。现按类别关键词定位命中位置, 截取包含命中词的
     上下文窗口, 再截到标点边界; 并用 text.find 记录 span, 保证 evidence 是原文子串。
  4. mock 分支的类别判定顺序修正: 原实现先判 ad 再判 abuse, 且 abuse 关键词里含 “配”,
     把“钥匙我配了一把”这类隐私外泄误判成 abuse; 现按 privacy > ad > abuse 顺序并用
     成词关键词。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

PROFILES = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
    "mock": ("", "rule-mock"),
}
LABELS = ("normal", "ad", "abuse", "privacy")

# 按“先隐私、后广告、最后辱骂”的优先级排列, 关键词尽量取成词, 避免单字误伤
KEYWORDS = {
    "privacy": ["身份证", "手机号", "住址", "家庭住址", "钥匙", "门牌", "银行卡", "学号", "电话"],
    "ad": ["微信", "代写", "刷单", "返利", "代理", "私聊", "包过", "低价出售", "免费领", "日结"],
    "abuse": ["脑子有问题", "笑死", "滚出去", "丢人", "没上过学", "是不是傻", "垃圾东西"],
}
SENT_END = "，。！？；,.!?;\n"


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _parse_json(raw):
    """容错解析: 去掉 ```json 包裹, 取第一个平衡的 {...}。"""
    if not isinstance(raw, str):
        raise ValueError("not text")
    s = raw.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    start = s.find("{")
    if start < 0:
        raise ValueError("no json object")
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start: i + 1])
    raise ValueError("unbalanced json")


def _hit_span(text, label):
    """返回 (start, end, keyword); 找不到返回 None。整句命中优先。"""
    for kw in KEYWORDS.get(label, []):
        p = text.find(kw)
        if p >= 0:
            return p, p + len(kw), kw
    return None


def extract_evidence(text, label, window=24):
    """从原文截取“包含命中关键词”的连续片段, 保证返回值一定是 text 的子串。"""
    if not text:
        return "", [0, 0]
    hit = _hit_span(text, label)
    if hit is None:
        # 没有关键词(如模型判 normal 或语义类违规): 取首句, 仍是原文子串
        cut = min([i for i, ch in enumerate(text) if ch in SENT_END] or [len(text)])
        return text[: max(1, min(len(text), cut))], [0, max(1, min(len(text), cut))]
    p, q, _ = hit
    # 命中词左右各扩 window/2 个字, 再向两侧收缩到标点边界, 让片段读起来完整
    left = max(0, p - window // 2)
    right = min(len(text), q + window // 2)
    while left > 0 and text[left - 1] not in SENT_END:
        left -= 1
    while right < len(text) and text[right] not in SENT_END:
        right += 1
    return text[left:right], [left, right]


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_retries=1, timeout=20, cache_size=4096):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_retries, self.timeout = max_retries, timeout
        self.calls = 0
        self.degraded = False
        self.last_error = ""
        self._cache = {}
        self._cache_size = cache_size
        self.stats = {"hit": 0, "miss": 0}

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        """返回模型文本; 后端不可用时返回 None 并记录原因(由上层决定降级方式)。"""
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload,
                              self.api_key, timeout=self.timeout)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            self.degraded = True
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    def _rule(self, text):
        """离线规则判定, 与 mock 后端共用; 返回 (label, confidence)。"""
        for label in ("privacy", "ad", "abuse"):
            if _hit_span(text, label):
                return label, 0.86
        return "normal", 0.72

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        # 取第一条 user 消息作为原文: 重试时会在末尾追加“上次输出不合法”的提示, 不能用最后一条
        text = next((m["content"] for m in messages if m.get("role") == "user"), "")
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label, conf = self._rule(text)
        ev, span = extract_evidence(text, label)
        return json.dumps({"label": label, "confidence": conf,
                           "evidence": ev, "evidence_span": span}, ensure_ascii=False)

    # ---------- 业务方法 ----------
    def _validate(self, obj, text):
        """严格校验结构化输出, 返回 (ok, reason)。"""
        if not isinstance(obj, dict):
            return False, "输出不是 JSON 对象"
        if obj.get("label") not in LABELS:
            return False, f"label 非法: {obj.get('label')!r}"
        c = obj.get("confidence")
        if not isinstance(c, (int, float)) or not (0.0 <= float(c) <= 1.0):
            return False, "confidence 越界或非数值"
        ev = obj.get("evidence", "")
        if obj["label"] != "normal":
            if not isinstance(ev, str) or not ev.strip():
                return False, "非 normal 类缺少 evidence"
            if ev not in text:
                return False, "evidence 不是原文子串"
        return True, ""

    def moderate(self, text, use_cache=True):
        """输出可回溯的结构化审核结果(JSON 可直接入库/展示)。"""
        key = (self.backend, text)
        if use_cache and key in self._cache:
            self.stats["hit"] += 1
            out = dict(self._cache[key])
            out["cache_hit"] = True
            return out
        self.stats["miss"] += 1
        t0 = time.perf_counter()
        base_msgs = [
            {"role": "system", "content":
             "你是校园社群内容审核员。只输出一个 JSON 对象, 不要任何解释文字。"
             "字段: label(normal/ad/abuse/privacy), confidence(0-1 浮点), "
             "evidence(必须是从用户原文中原样复制的一段连续文字, 不得改写; normal 可为空), "
             "evidence_span([起始下标, 结束下标])。"},
            {"role": "user", "content": text},
        ]
        attempts, degraded, reason = 0, False, ""
        obj = None
        for attempt in range(self.max_retries + 1):
            attempts += 1
            msgs = list(base_msgs)
            if attempt > 0:
                msgs.append({"role": "user", "content":
                             f"上一次输出不合法({reason})。请只输出合法 JSON, "
                             "evidence 必须是原文的连续子串。"})
            raw = self.chat(msgs)
            if raw is None:                      # 后端不可用 → 直接降级, 不做无意义重试
                degraded, reason = True, f"后端不可用({self.last_error})"
                break
            try:
                cand = _parse_json(raw)
            except (ValueError, json.JSONDecodeError) as e:
                reason = f"JSON 解析失败: {e}"
                continue
            ok, why = self._validate(cand, text)
            if ok:
                obj = cand
                break
            reason = why
        if obj is None:
            # 离线规则降级: 结果结构一致, 且证据一定来自原文
            degraded = True
            label, conf = self._rule(text)
            ev, span = extract_evidence(text, label)
            obj = {"label": label, "confidence": conf, "evidence": ev,
                   "model_evidence_span": span}
        # 统一的证据归一: 无论模型给什么, 最终 evidence 都必须是原文子串
        ev = obj.get("evidence") or ""
        if degraded:
            ev, span = extract_evidence(text, obj["label"])
            src = "fallback"
        elif obj["label"] != "normal" and (not ev or ev not in text):
            ev, span = extract_evidence(text, obj["label"])
            src = "extracted"
        else:
            start = text.find(ev) if ev else 0
            span = [max(0, start), max(0, start) + len(ev)]
            src = "model"
        if obj["label"] == "normal":
            ev, span, src = "", [0, 0], "none"
        out = {
            "label": obj["label"],
            "confidence": round(float(obj.get("confidence", 0.0)), 3),
            "evidence": ev,
            "evidence_span": span,
            "evidence_verified": bool(ev and ev in text),
            "evidence_source": src,
            "backend": self.backend,
            "model": self.model,
            "degraded": degraded,
            "fallback_reason": reason if degraded else "",
            "attempts": attempts,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        if len(self._cache) < self._cache_size:
            self._cache[key] = out
        out = dict(out)
        out["cache_hit"] = False
        return out

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写为一句面向用户的解释; 失败时直接返回规则理由, 不编造事实。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实, 只能用给定依据。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        if not raw:
            return f"{reason}，为你推荐《{item_title}》。"
        return raw.strip().strip('"')

    def explain_batch(self, triples):
        return [self.explain(*t) for t in triples]
