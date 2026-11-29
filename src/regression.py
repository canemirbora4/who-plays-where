"""Custom regressor: one ordinary least-squares model per position.

EA computes OVR with a position-specific weighting of the attributes, so a separate linear model
per position can learn a different weight vector per position (a global linear model with a
position one-hot can only shift the intercept).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression


class PerPositionLinear(RegressorMixin, BaseEstimator):
    def __init__(self, features=None):
        self.features = features

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, float)
        pos = X["Position"].to_numpy()
        self.models_ = {p: LinearRegression().fit(X.loc[pos == p, self.features], y[pos == p])
                        for p in np.unique(pos)}
        return self

    def predict(self, X: pd.DataFrame):
        out = np.empty(len(X))
        pos = X["Position"].to_numpy()
        for p, m in self.models_.items():
            mask = pos == p
            if mask.any():
                out[mask] = m.predict(X.loc[mask, self.features])
        return out
