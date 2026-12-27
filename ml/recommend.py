"""推荐算法: Popularity / ItemKNN / MF / SocialMF, 以及针对冷启动的改进版 SocialMF-Cold。

修复点(均与注释不一致):
  1. MF/SocialMF 的 SGD 中先用新 P_i 计算 Q_j 的梯度(顺序更新), 且把 L2 惩罚写成
     lr*lam*P_i 的乘法衰减, 与注释里的目标函数 min ||R-PQ^T||^2 + lam(||P||^2+||Q||^2) 不符。
     现改为用同一时刻的旧向量同步更新, 并把 L2 作为独立梯度项。
  2. SocialMF 里算了 D = W.sum(axis=1) 却从未使用, 社交正则既没按度归一, 也没有系数 2,
     导致 alpha 的实际强度与注释描述的 sum_ij W_ij||P_i-P_j||^2 不一致。
  3. 冷启动用户的 P_i 完全没有数据梯度, 只有社交项把它往 0 拉, 分数整体趋 0 后排序退化为
     随机(基线冷启动 P@10=0.01 的根因)。改进版把社交均值作为冷启动用户的先验向量, 并加
     热度先验兜底。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现余弦相似度传播用户已交互物品的分值。"""

    def __init__(self, topk=30, shrink=0.0):
        self.topk, self.shrink = topk, shrink

    def fit(self, R):
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        if self.topk < self.S_.shape[0]:
            for j in range(self.S_.shape[0]):
                keep = np.argsort(self.S_[j])[::-1][:self.topk]
                mask = np.zeros(self.S_.shape[0], dtype=bool)
                mask[keep] = True
                self.S_[j, ~mask] = 0.0
        return self

    def score(self, R):
        return R @ self.S_


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam*(||P||^2 + ||Q||^2), 逐条 SGD。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def _init(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))

    def fit(self, R):
        R = np.asarray(R, dtype=np.float64)
        self._init(R)
        self.loss_history_ = []
        for _ in range(self.epochs):
            sq = 0.0
            for i in range(R.shape[0]):
                for j in np.where(R[i] > 0)[0]:
                    pi, qj = self.P_[i].copy(), self.Q_[j].copy()   # 同步更新
                    err = R[i, j] - pi @ qj
                    sq += err ** 2
                    self.P_[i] = pi + self.lr * (err * qj - self.lam * pi)
                    self.Q_[j] = qj + self.lr * (err * pi - self.lam * qj)
            self.loss_history_.append(float(sq))
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
                 + alpha * sum_i (1/|N_i|) * sum_{j in N_i} W_ij * ||P_i - P_j||^2
    社交项按度归一(原实现算了 D 却没用), 梯度系数 2 也补上。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 normalize_social=True):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.normalize_social = normalize_social

    def fit(self, R, W):
        R = np.asarray(R, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        deg = W.sum(axis=1)
        self.loss_history_ = []
        for _ in range(self.epochs):
            sq = 0.0
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    pi, qj = self.P_[i].copy(), self.Q_[j].copy()
                    err = R[i, j] - pi @ qj
                    sq += err ** 2
                    self.P_[i] = pi + self.lr * (err * qj - self.lam * pi)
                    self.Q_[j] = qj + self.lr * (err * pi - self.lam * qj)
                if deg[i] > 1e-9:
                    # 社交梯度: sum_j w_ij (P_i - P_j), 按度归一后乘 2*alpha
                    d = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    if self.normalize_social:
                        d = d / deg[i]
                    self.P_[i] -= self.lr * 2 * self.alpha * d
            self.loss_history_.append(float(sq))
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMFCold(SocialMF):
    """改进版: 社交先验填充冷启动用户 + 社交热度兜底。

    训练后对“训练集交互 < min_inter”的用户:
      1) P_i 用社交邻居向量的加权均值覆盖(邻居越多越可信, 无邻居则用全站均值);
      2) 打分时把模型分与“社交邻居热度”按 beta 融合, 只在冷启动用户上生效,
         避免影响正常用户的排序。
    这样冷启动用户的排序同时用到“朋友喜欢什么”和“哪些内容被朋友点过”。
    """

    def __init__(self, min_inter=3, beta=0.3, **kw):
        super().__init__(**kw)
        self.min_inter, self.beta = min_inter, beta

    @staticmethod
    def _z(x):
        x = np.asarray(x, dtype=np.float64)
        s = x.std()
        return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)

    def fit(self, R, W):
        super().fit(R, W)
        self.R_ = np.asarray(R, dtype=np.float64)
        deg = W.sum(axis=1)
        # 社交热度: 邻居交互的加权平均(按度归一)
        self.friend_pop_ = np.zeros((R.shape[0], R.shape[1]))
        for i in range(R.shape[0]):
            if deg[i] > 1e-9:
                self.friend_pop_[i] = (W[i][:, None] * self.R_).sum(axis=0) / deg[i]
        self.cold_users_ = np.where((self.R_ > 0).sum(axis=1) < self.min_inter)[0]
        return self

    def fill_cold(self, R=None, W=None):
        """把冷启动用户的隐向量替换为社交邻居的加权均值。"""
        R = self.R_ if R is None else np.asarray(R, dtype=np.float64)
        deg = (W.sum(axis=1) if W is not None
               else np.ones(R.shape[0]))
        active = (R > 0).sum(axis=1) >= self.min_inter
        gmean = self.P_[active].mean(axis=0) if active.any() else np.zeros(self.k)
        for i in np.where(~active)[0]:
            if deg[i] > 1e-9 and W is not None:
                self.P_[i] = (W[i][:, None] * self.P_).sum(axis=0) / deg[i]
            else:
                self.P_[i] = gmean
        return self

    def score(self, R):
        S = self.P_ @ self.Q_.T
        if self.beta > 0:
            for i in self.cold_users_:
                S[i] = (1 - self.beta) * self._z(S[i]) + self.beta * self._z(self.friend_pop_[i])
        return S


class ColdStartBlend:
    """冷启动融合(最终方案): 常规用户用基座模型打分, 冷启动用户在基座分上叠加社交先验。

    S'_i = z(S_i) + w_social * z(friend_pop_i) + w_group * z(group_pop_i)   (仅冷启动用户)
      friend_pop_i: 社交邻居交互的加权平均(按度归一)
      group_pop_i : 同群体(同院系/同社群组)用户的平均交互, 作为无社交边时的群体先验
    z() 为逐用户标准差归一, 保证不同来源的分数量纲一致。
    """

    def __init__(self, base, W, groups, min_inter=3, w_social=0.5, w_group=0.5):
        self.base, self.W, self.groups = base, W, np.asarray(groups)
        self.min_inter, self.w_social, self.w_group = min_inter, w_social, w_group

    @staticmethod
    def _z(x):
        x = np.asarray(x, dtype=np.float64)
        s = x.std()
        return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)

    def fit(self, R, W=None):
        if W is not None and hasattr(self.base, "fit") and isinstance(self.base, SocialMF):
            self.base.fit(R, W)
        else:
            self.base.fit(R)
        self.R_ = np.asarray(R, dtype=np.float64)
        deg = self.W.sum(axis=1)
        n, m = self.R_.shape
        self.friend_pop_ = np.zeros((n, m))
        for i in range(n):
            if deg[i] > 1e-9:
                self.friend_pop_[i] = (self.W[i][:, None] * self.R_).sum(axis=0) / deg[i]
        self.group_pop_ = np.zeros((n, m))
        for g in np.unique(self.groups):
            msk = self.groups == g
            self.group_pop_[msk] = self.R_[msk].mean(axis=0)
        self.cold_users_ = np.where((self.R_ > 0).sum(axis=1) < self.min_inter)[0]
        return self

    def score(self, R):
        S = np.asarray(self.base.score(R), dtype=np.float64).copy()
        for i in self.cold_users_:
            if self.w_social > 0:
                S[i] += self.w_social * self._z(self.friend_pop_[i])
            if self.w_group > 0:
                S[i] += self.w_group * self._z(self.group_pop_[i])
        return S


def _rank_candidates(R_train_row, S_row, k):
    order = np.argsort(-S_row)
    out, used = [], set()
    for j in order:
        if R_train_row[j] == 0 and j not in used:
            out.append(j)
            used.add(j)
            if len(out) == k:
                break
    return out


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 候选池排除训练集已交互物品。"""
    hit = 0.0
    for i in range(R_train.shape[0]):
        cand = _rank_candidates(R_train[i], S[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (R_train.shape[0] * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = _rank_candidates(R_train[i], S[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def coverage_at_k(R_train, S, k=10):
    """物品覆盖率: 全站 Top-K 列表覆盖到的不同物品占比。"""
    seen = set()
    for i in range(R_train.shape[0]):
        seen.update(_rank_candidates(R_train[i], S[i], k))
    return len(seen) / S.shape[1]


def novelty_at_k(R_train, S, k=10):
    """新颖性: 推荐列表物品流行度倒数的均值(越小众越新颖)。"""
    pop = np.asarray(R_train).sum(axis=0) + 1.0
    vals = []
    for i in range(R_train.shape[0]):
        cand = _rank_candidates(R_train[i], S[i], k)
        vals.extend([1.0 / np.log1p(pop[j]) for j in cand])
    return float(np.mean(vals))


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数 < min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = _rank_candidates(R_train[i], S[i], k)
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))
