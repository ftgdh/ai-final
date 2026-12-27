"""数据加载、切分与特征构造。

修复点(原 data.build_text_matrix 只做了单字特征, 与注释“词袋 + 二元特征”不符):
  现在同时构造 单字 unigram 与 相邻两字 bigram 计数特征, 并可选做 L2 归一化。
所有特征只用 numpy, 便于逐行核对。
"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    if not os.path.isdir(data_dir):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", data_dir)
        if os.path.isdir(alt):
            data_dir = alt
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items, drop_noise=False):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。drop_noise 可剔除 5% 误点。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        if drop_noise and r.get("is_noise") == "1":
            continue
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def _grams(text):
    """单字 + 相邻两字, 描述性注释与实现一致。"""
    chars = list(text)
    grams = list(chars)
    grams += [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return grams


def build_text_matrix(texts, use_bigram=True, norm=True):
    """字符级 词袋(unigram) + 二元特征(bigram), 返回 X, y, vocab, labels。"""
    feats = [_grams(t["text"]) if use_bigram else list(t["text"]) for t in texts]
    vocab = {w: i for i, w in enumerate(sorted({g for fs in feats for g in fs}))}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, fs in enumerate(feats):
        for g in fs:
            X[i, vocab[g]] += 1.0
    if norm:
        n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        X = X / n
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def social_matrix(social, n_users):
    W = np.zeros((n_users, n_users), dtype=np.float32)
    for a, b, w in social_edges(social, n_users):
        W[a, b] = W[b, a] = w
    return W


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)
