"""Window lengths and scaling for the SPX and conditional Dow 10 datasets."""

import numpy as np

SEQ_LEN, PRED_LEN = 63, 21


class Scaler:
    """Fit per-column statistics on training data and serialize them for sampling."""

    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)

    @classmethod
    def fit(cls, values):
        values = np.asarray(values, dtype=np.float64)
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-8))

    def transform(self, values):
        return ((np.asarray(values) - self.mean) / self.scale).astype(np.float32)

    def inverse(self, values):
        return np.asarray(values) * self.scale + self.mean

    def state(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist()}
