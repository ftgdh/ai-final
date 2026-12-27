"""课内四大有监督算法的极简实现(仅 numpy)。

修复点:
  1. LogisticRegression 原实现中权重梯度用 sum(X^T err), 偏置梯度却用 err.mean(),
     两者相差 n 倍, 注释声称是“全批量梯度下降”, 实际偏置几乎不更新。现统一为按样本
     均值求梯度, 并把每一步的交叉熵+L2 损失记录在 loss_history_, 可画收敛曲线。
  2. GaussianNB 的 log 似然补上 -0.5*log(2*pi*v) 常数项, 与多元高斯密度定义一致。
  3. DecisionTree 分裂时不复制分裂判决所需的最小样本数检查, 现补充分裂收益阈值。
"""
import numpy as np


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _onehot(y, n_cls):
    Y = np.zeros((len(y), n_cls))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class LogisticRegression:
    """多分类逻辑回归(softmax), 损失 = 交叉熵 + 0.5*l2*||W||^2, 全批量梯度下降。"""

    def __init__(self, lr=0.5, epochs=400, l2=0.01, tol=1e-7):
        self.lr, self.epochs, self.l2, self.tol = lr, epochs, l2, tol

    def fit(self, X, y):
        y = np.asarray(y)
        X = np.asarray(X, dtype=np.float64)
        self.n_cls_ = int(y.max()) + 1
        n, d = X.shape
        self.w_ = np.zeros((d, self.n_cls_))
        self.b_ = np.zeros(self.n_cls_)
        Y = _onehot(y, self.n_cls_)
        self.loss_history_ = []
        self.diverged_ = False
        prev = np.inf
        for _ in range(self.epochs):
            Z = X @ self.w_ + self.b_
            P = _softmax(Z)
            eps = 1e-12
            ce = -(Y * np.log(P + eps)).sum(axis=1).mean()
            loss = ce + 0.5 * self.l2 * (self.w_ ** 2).sum()
            if not np.isfinite(loss):          # 学习率过大导致发散, 保留上一步参数
                self.diverged_ = True
                self.w_, self.b_ = w_prev, b_prev
                break
            self.loss_history_.append(float(loss))
            err = (P - Y) / n                      # 与注释一致的“均值”梯度
            w_prev, b_prev = self.w_.copy(), self.b_.copy()
            self.w_ -= self.lr * (X.T @ err + self.l2 * self.w_)
            self.b_ -= self.lr * err.sum(axis=0)
            if abs(prev - loss) < self.tol:
                break
            prev = loss
        return self

    def predict(self, X):
        return (X @ self.w_ + self.b_).argmax(axis=1)

    def predict_proba(self, X):
        return _softmax(X @ self.w_ + self.b_)


class KNN:
    """K 近邻, 欧氏距离, 距离倒数为权重的加权投票。"""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        return self

    def predict(self, X):
        out = []
        for row in np.asarray(X):
            d = np.sqrt(((self.X_ - row) ** 2).sum(axis=1))
            idx = np.argsort(d)[:min(self.k, len(d))]
            w = 1.0 / (d[idx] + 1e-6)
            votes = {}
            for i, ww in zip(idx, w):
                votes[self.y_[i]] = votes.get(self.y_[i], 0) + ww
            out.append(max(votes, key=votes.get))
        return np.array(out)


class GaussianNB:
    """高斯朴素贝叶斯: log P(c) + sum log N(x_d; mu, var)。"""

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.cls_ = np.unique(y)
        self.theta_, self.var_, self.prior_ = [], [], []
        for c in self.cls_:
            Xc = X[y == c]
            self.theta_.append(Xc.mean(axis=0))
            self.var_.append(Xc.var(axis=0) + 1e-9)
            self.prior_.append(len(Xc) / len(y))
        self.theta_, self.var_ = np.array(self.theta_), np.array(self.var_)
        self.prior_ = np.array(self.prior_)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        logp = []
        for k in range(len(self.cls_)):
            t, v = self.theta_[k], self.var_[k]
            ll = -0.5 * (((X - t) ** 2) / v + np.log(v) + np.log(2 * np.pi)).sum(axis=1)
            logp.append(ll + np.log(self.prior_[k]))
        return self.cls_[np.argmax(np.array(logp), axis=0)]


class DecisionTree:
    """CART 分类树, 基尼指数选择分裂点, max_depth / min_samples_leaf 剪枝。"""

    def __init__(self, max_depth=6, min_samples_leaf=2, min_gain=1e-3):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return float(1.0 - (p ** 2).sum())

    def _best_split(self, X, y):
        n, d = X.shape
        best = (None, None, 1e9)
        for f in range(d):
            vals = np.unique(X[:, f])
            for v in vals:
                left = X[:, f] <= v
                if left.sum() < self.min_samples_leaf or (~left).sum() < self.min_samples_leaf:
                    continue
                g = (left.sum() * self._gini(y[left])
                     + (~left).sum() * self._gini(y[~left])) / n
                if g < best[2]:
                    best = (f, v, g)
        return best

    def _build(self, X, y, depth):
        node = {"pred": int(np.bincount(y).argmax())}
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node
        f, v, g = self._best_split(X, y)
        if f is None or self._gini(y) - g <= self.min_gain:
            return node
        left = X[:, f] <= v
        node.update({"f": f, "v": v,
                     "left": self._build(X[left], y[left], depth + 1),
                     "right": self._build(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        self.root_ = self._build(np.asarray(X, dtype=np.float64), np.asarray(y), 0)
        return self

    def _one(self, x, node):
        while "f" in node:
            node = node["left"] if x[node["f"]] <= node["v"] else node["right"]
        return node["pred"]

    def predict(self, X):
        return np.array([self._one(x, self.root_) for x in np.asarray(X)])


MODELS = {
    "logreg": LogisticRegression,
    "knn": KNN,
    "nb": GaussianNB,
    "tree": DecisionTree,
}
