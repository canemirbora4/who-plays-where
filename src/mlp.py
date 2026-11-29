"""PyTorch multilayer perceptron for the 11-class position problem (the deep learning method)."""
import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

N_CLASSES = 11


@dataclass
class MLPConfig:
    n_layers: int = 3          # hidden layers; widths halve each layer: 256 -> 128 -> 64
    width: int = 256
    dropout: float = 0.3
    batchnorm: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-4  # AdamW (decoupled L2 regularisation)
    class_weight: str | None = None   # None or "balanced"
    label_smoothing: float = 0.0
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 20          # early stopping on validation macro-F1
    restore_best: bool = True   # keep the best-validation epoch (False = keep the last epoch)
    val_fraction: float = 0.15  # carved out of the training data for early stopping

    def hidden_sizes(self):
        return [max(self.width // 2 ** i, 16) for i in range(self.n_layers)]


class MLP(nn.Module):
    def __init__(self, n_in: int, cfg: MLPConfig):
        super().__init__()
        layers, d = [], n_in
        for h in cfg.hidden_sizes():
            layers.append(nn.Linear(d, h))
            if cfg.batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, x):
        return self.head(self.body(x))


class TorchMLPClassifier:
    """Minimal sklearn-style wrapper: fit / predict / predict_proba / embed."""

    def __init__(self, cfg: MLPConfig, seed: int = 0):
        self.cfg, self.seed = cfg, seed

    def _t(self, X):
        return torch.as_tensor(self.scaler.transform(X), dtype=torch.float32)

    def fit(self, X, y):
        cfg = self.cfg
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=cfg.val_fraction, stratify=y, random_state=self.seed)
        self.scaler = StandardScaler().fit(X_fit)
        Xf, Xv = self._t(X_fit), self._t(X_val)
        yf, yv = torch.as_tensor(y_fit), torch.as_tensor(y_val)

        w = None
        if cfg.class_weight == "balanced":
            w = torch.as_tensor(compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y_fit),
                                dtype=torch.float32)
        self.model = MLP(X.shape[1], cfg)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=8)

        self.history, best_f1, best_state, wait = [], -1.0, None, 0
        for epoch in range(1, cfg.max_epochs + 1):
            self.model.train()
            for idx in np.array_split(rng.permutation(len(yf)), int(np.ceil(len(yf) / cfg.batch_size))):
                if len(idx) < 2:   # BatchNorm needs > 1 sample
                    continue
                opt.zero_grad()
                loss = F.cross_entropy(self.model(Xf[idx]), yf[idx], weight=w,
                                       label_smoothing=cfg.label_smoothing)
                loss.backward()
                opt.step()

            # Monitoring: plain (unweighted) cross-entropy, accuracy and macro-F1 on fit / val parts
            self.model.eval()
            with torch.no_grad():
                lf, lv = self.model(Xf), self.model(Xv)
            pv = lv.argmax(1).numpy()
            rec = {"epoch": epoch,
                   "train_loss": F.cross_entropy(lf, yf).item(),
                   "val_loss": F.cross_entropy(lv, yv).item(),
                   "train_acc": (lf.argmax(1) == yf).float().mean().item(),
                   "val_acc": float((pv == y_val).mean()),
                   "val_f1": f1_score(y_val, pv, average="macro"),
                   "lr": opt.param_groups[0]["lr"]}
            self.history.append(rec)
            sched.step(rec["val_f1"])
            if rec["val_f1"] > best_f1 + 1e-4:
                best_f1, best_state, wait = rec["val_f1"], copy.deepcopy(self.model.state_dict()), 0
                self.best_epoch = epoch
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        if cfg.restore_best:
            self.model.load_state_dict(best_state)
        else:
            self.best_epoch = len(self.history)
        self.model.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            return torch.softmax(self.model(self._t(X)), 1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def embed(self, X):
        """Activations of the last hidden layer (the learned representation)."""
        with torch.no_grad():
            return self.model.body(self._t(X)).numpy()

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def config_dict(self):
        return asdict(self.cfg)
