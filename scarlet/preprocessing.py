"""Leakage-free fold-wise tabular preprocessing with explicit missingness indicators."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class FoldPreprocessor:
    """Fit median imputation and z-standardization strictly on training partitions."""

    def __init__(self, include_missing: bool = True):
        self.include_missing = include_missing
        self.imputer_: SimpleImputer | None = None
        self.scaler_: StandardScaler | None = None

    def fit(self, x: np.ndarray) -> "FoldPreprocessor":
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = self.imputer_.fit_transform(x)
        self.scaler_ = StandardScaler().fit(imputed)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.imputer_ is None or self.scaler_ is None:
            raise RuntimeError("FoldPreprocessor must be fitted before transform().")
        z = self.scaler_.transform(self.imputer_.transform(x))
        if self.include_missing:
            z = np.concatenate([z, np.isnan(x).astype(float)], axis=1)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite values encountered after preprocessing.")
        return z.astype(np.float32)
