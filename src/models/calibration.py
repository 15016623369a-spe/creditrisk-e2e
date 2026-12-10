"""概率校准：只在 Valid 上拟合，固定后应用到 OOT。

Platt Scaling：对 logit(p) 做一元逻辑回归，平移/缩放 log-odds，可纠正整体先验漂移导致的系统性高估；
Isotonic Regression：保序分段常数映射，更灵活，但在小样本区间可能过拟合。两者都不改变排序（Isotonic 可能产生并列）。
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), np.asarray(y))
        self.slope, self.intercept = float(self.lr.coef_[0, 0]), float(self.lr.intercept_[0])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.slope * _logit(p)[:, 0] + self.intercept)))


class IsotonicCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(np.asarray(p, float), np.asarray(y, float))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.iso.predict(np.asarray(p, dtype=float))
