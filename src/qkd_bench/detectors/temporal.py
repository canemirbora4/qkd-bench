"""D2: XGBoost on temporal statistics, D3: LSTM over the last windows, D4: Isolation Forest.

D2 follows Isha et al. 2026, "Beyond the QBER Threshold: A Temporal QBER Based Machine
Learning Framework for Multi Attack Detection in BB84 QKD", arXiv:2608.04047.
D3 follows the classical LSTM baseline of Al-Kuwari et al. 2026, "Resisting Quantum Key
Distribution Attacks Using Quantum Machine Learning", IET Quantum Communication 7(1),
e70028, arXiv:2509.14282.
D4 follows the one-class detector of Mohamed & Al-Kuwari 2026, "Adversarial Learning Game
for Intrusion Detection in Quantum Key Distribution", arXiv:2603.03502.
None of the papers publishes code; these are our implementations in their spirit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Detector, Standardizer, as_float, check_input, feature_columns, run_order, unsort
from .simple import fit_xgb

WINDOW = 10

TEMPORAL_SIGNALS = ("qber", "qber_z", "qber_x", "qber_z-qber_x", "click_rate", "double_click_rate",
                    "d1_share", "corr_zx", "corr_xz", "gain_signal", "gain_decoy", "y1_lower_r5",
                    "e1_upper_r5", "ici_short")
TEMPORAL_STATS = ("mean", "std", "min", "max", "last_minus_mean", "slope", "max_step", "acf1")


def _signal_matrix(X: pd.DataFrame) -> np.ndarray:
    cols = []
    for s in TEMPORAL_SIGNALS:
        if s == "qber_z-qber_x":
            cols.append(X["qber_z"].to_numpy(float) - X["qber_x"].to_numpy(float))
        else:
            cols.append(X[s].to_numpy(float))
    return np.column_stack(cols)


def _stats(v: np.ndarray) -> list[float]:
    """Statistics of one signal over the available history (oldest first), NaN-aware."""
    t = np.flatnonzero(~np.isnan(v))
    if len(t) == 0:
        return [np.nan] * len(TEMPORAL_STATS)
    x = v[t]
    m = x.mean()
    n = len(x)
    slope = float(np.polyfit(t, x, 1)[0]) if n >= 2 else 0.0
    step = float(np.abs(np.diff(x)).max()) if n >= 2 else 0.0
    d = x - m
    denom = float((d * d).sum())
    acf1 = float((d[:-1] * d[1:]).sum() / denom) if n >= 3 and denom > 0 else np.nan
    return [m, x.std(), x.min(), x.max(), x[-1] - m, slope, step, acf1]


def temporal_features(X: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Per row: statistics of TEMPORAL_SIGNALS over the last `window` windows of its run
    (current one included, fewer at the start of a run), plus the current FEATURE_COLUMNS."""
    order, _, run_start = run_order(X)
    sig = _signal_matrix(X)[order]
    n_sig = sig.shape[1]
    out = np.empty((len(X), n_sig * len(TEMPORAL_STATS)))
    for i in range(len(X)):
        lo = max(run_start[i], i - window + 1)
        block = sig[lo:i + 1]
        out[i] = [v for j in range(n_sig) for v in _stats(block[:, j])]
    names = [f"{s}__{st}" for s in TEMPORAL_SIGNALS for st in TEMPORAL_STATS]
    temporal = pd.DataFrame(unsort(out, order), columns=names, index=X.index)
    current = X[feature_columns(X)]
    return pd.concat([current, temporal], axis=1)


class XGBTemporal(Detector):
    """D2: XGBoost on temporal statistics of the last W = 10 windows plus the current window.

    In the spirit of Isha et al. 2026 (arXiv:2608.04047). For 14 signals (QBER per basis
    and their difference, click and double-click rates, detector balance, discarded-round
    correlations, decoy gains and estimates, short inter-click gaps): mean, std, min, max,
    last minus mean, least-squares slope, largest step, lag-1 autocorrelation. Their
    spectral group is replaced by the lag-1 autocorrelation (10 points are too few for a
    spectrum). Same XGBoost settings as D1.
    """

    name = "xgb_temporal"
    history = WINDOW

    def fit(self, X, y, X_val=None, y_val=None):
        check_input(X)
        F = temporal_features(X)
        self.cols = list(F.columns)
        F_val = temporal_features(X_val)[self.cols].to_numpy(float) if X_val is not None else None
        self.model = fit_xgb(F.to_numpy(float), np.asarray(y, int), F_val,
                             None if y_val is None else np.asarray(y_val, int), self.seed)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        check_input(X)
        return self.model.predict_proba(temporal_features(X)[self.cols].to_numpy(float))[:, 1]


def sequences(A: np.ndarray, X: pd.DataFrame, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """(N, window, F) histories in sorted run order; the first window of a run is repeated
    to fill the history at the start. Returns (sequences, order)."""
    order, _, run_start = run_order(X)
    S = A[order]
    idx = np.arange(len(X))[:, None] + np.arange(-window + 1, 1)[None, :]
    idx = np.maximum(idx, run_start[:, None])
    return S[idx], order


class LSTMDetector(Detector):
    """D3: LSTM over the last W = 10 windows of standardized features.

    Classical LSTM baseline of Al-Kuwari et al. 2026 (arXiv:2509.14282): one layer, hidden
    size 32. Dropout 0.1, a linear layer to one logit, BCE loss, Adam lr 1e-3, batch 256,
    at most 40 epochs, early stopping on validation loss (patience 5). The paper feeds its
    9 features as a 9-step sequence; we use 10 time steps of all features.
    """

    name = "lstm"
    history = WINDOW
    hidden = 32
    dropout = 0.1
    lr = 1e-3
    batch_size = 256
    max_epochs = 40
    patience = 5

    def _seq(self, X):
        A = self.scaler.transform(as_float(X, self.cols))
        return sequences(A, X)

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from torch import nn

        check_input(X)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        try:
            torch.manual_seed(self.seed)
            self.cols = feature_columns(X)
            self.scaler = Standardizer().fit(as_float(X, self.cols))
            S, order = self._seq(X)
            yt = torch.tensor(np.asarray(y, float)[order], dtype=torch.float32)
            St = torch.tensor(S, dtype=torch.float32)
            if X_val is not None and y_val is not None:
                Sv, ov = self._seq(X_val)
                Svt = torch.tensor(Sv, dtype=torch.float32)
                yvt = torch.tensor(np.asarray(y_val, float)[ov], dtype=torch.float32)
            else:
                Svt = yvt = None

            self.net = _LSTMNet(len(self.cols), self.hidden, self.dropout)
            opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
            loss_fn = nn.BCEWithLogitsLoss()
            gen = torch.Generator().manual_seed(self.seed)
            best, best_state, bad = np.inf, None, 0
            self.epochs_run = 0
            for _ in range(self.max_epochs):
                self.net.train()
                perm = torch.randperm(len(St), generator=gen)
                for b in range(0, len(St), self.batch_size):
                    i = perm[b:b + self.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(self.net(St[i]), yt[i])
                    loss.backward()
                    opt.step()
                self.epochs_run += 1
                if Svt is None:
                    continue
                self.net.eval()
                with torch.no_grad():
                    vloss = float(loss_fn(self.net(Svt), yvt))
                if vloss < best - 1e-6:
                    best, bad = vloss, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            if best_state is not None:
                self.net.load_state_dict(best_state)
            self.net.eval()
        finally:
            torch.set_num_threads(threads)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        check_input(X)
        S, order = self._seq(X)
        with torch.no_grad():
            logits = self.net(torch.tensor(S, dtype=torch.float32)).numpy().astype(float)
        return unsort(logits, order)


def _LSTMNet(n_in: int, hidden: int, dropout: float):
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)

    return Net()


class IsolationForestDetector(Detector):
    """D4: Isolation Forest on the current window's standardized features, honest windows only.

    One-class detector of Mohamed & Al-Kuwari 2026 (arXiv:2603.03502), without their
    adversarial co-training and temporal model. n_estimators=300; score = -score_samples.
    """

    name = "iforest"
    history = 1
    supervised = False
    n_estimators = 300

    def fit(self, X, y, X_val=None, y_val=None):
        from sklearn.ensemble import IsolationForest

        check_input(X)
        if y is not None:
            X = X[np.asarray(y) == 0]
        self.cols = feature_columns(X)
        A = as_float(X, self.cols)
        self.scaler = Standardizer().fit(A)
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed)
        self.model.fit(self.scaler.transform(A))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        check_input(X)
        return -self.model.score_samples(self.scaler.transform(as_float(X, self.cols)))
