"""MDN para log10(chla) con entradas tabulares (entrega 3).

Copia de notebooks/17_entrega_final/3_modelos/mdn_tabular.py del repo ProyectoAA, sin aplicar_smoter (solo hace
falta al entrenar y depende de smogn). Los .joblib de los MDN referencian `mdn_tabular.MDNTabular`,
así que este módulo tiene que llamarse igual y poder importarse al deserializarlos.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, RegressorMixin


class MDN(nn.Module):
    def __init__(self, n_in, n_out=1, n_mix=5, hidden=100, n_layers=5, dropout=0.0, sigma_min=1e-3):
        super().__init__()
        self.n_out, self.n_mix, self.sigma_min = n_out, n_mix, sigma_min

        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.LeakyReLU(0.01)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden
        self.body = nn.Sequential(*layers)

        self.pi_head = nn.Linear(hidden, n_mix)
        self.mu_head = nn.Linear(hidden, n_mix * n_out)
        self.sigma_head = nn.Linear(hidden, n_mix * n_out)

    def forward(self, x):
        h = self.body(x)
        log_pi = F.log_softmax(self.pi_head(h), dim=-1)
        mu = self.mu_head(h).view(-1, self.n_mix, self.n_out)
        sigma = F.softplus(self.sigma_head(h)).view(-1, self.n_mix, self.n_out) + self.sigma_min
        return log_pi, mu, sigma


def mdn_nll(log_pi, mu, sigma, y):
    y = y.unsqueeze(1)
    log_prob = -0.5 * (((y - mu) / sigma) ** 2 + 2 * torch.log(sigma) + math.log(2 * math.pi))
    log_prob = log_prob.sum(-1)
    return -torch.logsumexp(log_pi + log_prob, dim=-1).mean()


@dataclass
class Scaler:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, a):
        med = np.nanmedian(a, axis=0)
        iqr = np.nanpercentile(a, 75, axis=0) - np.nanpercentile(a, 25, axis=0)
        return cls(med, np.where(iqr > 0, iqr, 1.0))

    def transform(self, a):
        return (a - self.center) / self.scale

    def inverse(self, a):
        return a * self.scale + self.center


class MDNTabular(RegressorMixin, BaseEstimator):
    """Ensamble de MDN para y = log10(chla).

    Entradas con escalado robusto (mediana/IQR del train) recortado a ±10. Cada red separa el 15 %
    del train para parada temprana por NLL. Estimación = mediana entre redes de la media de la
    gaussiana dominante.
    """

    def __init__(self, n_models=3, n_mix=3, hidden=32, n_layers=2, lr=2e-3, weight_decay=1e-2,
                 epochs=300, patience=40, batch=128, val_frac=0.15, seed=0):
        self.n_models = n_models
        self.n_mix = n_mix
        self.hidden = hidden
        self.n_layers = n_layers
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.batch = batch
        self.val_frac = val_frac
        self.seed = seed

    def fit(self, X, y):
        torch.set_num_threads(1)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X, y = np.asarray(X, float), np.asarray(y, float)[:, None]
        self.n_features_in_ = X.shape[1]
        self.xs_, self.ys_ = Scaler.fit(X), Scaler.fit(y)
        xt = torch.tensor(np.clip(self.xs_.transform(X), -10, 10), dtype=torch.float32)
        yt = torch.tensor(self.ys_.transform(y), dtype=torch.float32)
        self.members_ = []
        for m in range(self.n_models):
            torch.manual_seed(self.seed + m)
            perm = np.random.default_rng(self.seed + m).permutation(len(X))
            nv = max(int(self.val_frac * len(X)), 1)
            iv, it = torch.tensor(perm[:nv]), torch.tensor(perm[nv:])
            net = MDN(X.shape[1], 1, self.n_mix, self.hidden, self.n_layers)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            mejor, estado, sin_mejora = np.inf, None, 0
            for _ in range(self.epochs):
                net.train()
                for i in torch.randperm(len(it)).split(self.batch):
                    idx = it[i]
                    loss = mdn_nll(*net(xt[idx]), yt[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    nll = mdn_nll(*net(xt[iv]), yt[iv]).item()
                if nll < mejor:
                    mejor, estado, sin_mejora = nll, copy.deepcopy(net.state_dict()), 0
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.patience:
                        break
            net.load_state_dict(estado)
            self.members_.append(net.eval())
        return self

    def predict(self, X):
        x = torch.tensor(np.clip(self.xs_.transform(np.asarray(X, float)), -10, 10), dtype=torch.float32)
        est = []
        with torch.no_grad():
            for net in self.members_:
                log_pi, mu, _ = net(x)
                top = log_pi.argmax(-1)
                est.append(mu[torch.arange(len(top)), top, 0].numpy() * self.ys_.scale[0] + self.ys_.center[0])
        return np.median(np.stack(est), axis=0)
