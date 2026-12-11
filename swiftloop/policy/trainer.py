import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from .predictor import Predictor


class PredictorTrainer:
    def __init__(self, d_in, hidden_options=(0, 256), epochs=6, n_folds=5, batch=4096, chunk=32768, lr=1e-3,
                 mlp_margin=0.005, select_epochs=True, seed=0, device="cuda"):
        self.d_in = d_in
        self.hidden_options = hidden_options
        self.epochs = epochs
        self.n_folds = n_folds
        self.batch = batch
        self.chunk = chunk
        self.lr = lr
        self.mlp_margin = mlp_margin
        self.select_epochs = select_epochs
        self.seed = seed
        self.device = device

    def fit(self, X, y, groups, weights=None):
        torch.manual_seed(self.seed)
        y = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        w = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        rows = torch.arange(len(y), device=self.device)
        mu, sd = self._moments(X, rows)
        fold = self._folds(np.asarray(groups))
        report, hidden, epochs = {}, self.hidden_options[0], self.epochs
        if self.select_epochs or len(self.hidden_options) > 1:
            report = {h: self._cross_validate(X, y, w, fold, h, mu, sd) for h in self.hidden_options}
            hidden = max(self.hidden_options, key=lambda h: self._cv_score(report[h], h))
            epochs = report[hidden]["epochs"]
        net, states = self._train(X, y, w, rows, hidden, epochs, mu, sd)
        net.load_state_dict(states[-1])
        summary = {"hidden": hidden, "epochs": epochs, "cv": {str(h): r for h, r in report.items()}}
        return net.eval(), summary

    @torch.no_grad()
    def predict(self, net, X, rows):
        net.eval()
        return torch.cat([net(X(rows[i:i + self.chunk])) for i in range(0, len(rows), self.chunk)])

    def _cv_score(self, r, hidden):
        return r["oof_spearman"] - (self.mlp_margin if hidden else 0.0)

    def _moments(self, X, rows):
        s1 = torch.zeros(self.d_in, dtype=torch.float64, device=rows.device)
        s2 = torch.zeros_like(s1)
        for i in range(0, len(rows), self.chunk):
            x = X(rows[i:i + self.chunk]).double()
            s1 += x.sum(0)
            s2 += (x * x).sum(0)
        mu = s1 / len(rows)
        return mu.float(), (s2 / len(rows) - mu * mu).clamp(min=1e-8).sqrt().float()

    def _folds(self, groups):
        uniq = np.unique(groups)
        fold_of = dict(zip(uniq, np.random.default_rng(self.seed).permutation(len(uniq)) % self.n_folds))
        return np.array([fold_of[g] for g in groups])

    def _cross_validate(self, X, y, w, fold, hidden, mu, sd):
        epochs = list(range(self.epochs)) if self.select_epochs else [self.epochs - 1]
        oof = torch.zeros(len(epochs), len(y), device=self.device)
        for f in range(self.n_folds):
            tr = torch.as_tensor(np.nonzero(fold != f)[0], device=self.device)
            te = torch.as_tensor(np.nonzero(fold == f)[0], device=self.device)
            net, states = self._train(X, y, w, tr, hidden, self.epochs, mu, sd)
            for i, e in enumerate(epochs):
                net.load_state_dict(states[e])
                oof[i, te] = self.predict(net, X, te)
        yc = y.cpu().numpy()
        rho = [float(spearmanr(oof[i].cpu().numpy(), yc).statistic) for i in range(len(epochs))]
        best = int(np.argmax(rho))
        return {"epochs": epochs[best] + 1, "oof_spearman": rho[best]}

    def _train(self, X, y, w, rows, hidden, epochs, mu, sd):
        net = Predictor(self.d_in, hidden).to(self.device)
        net.mu.copy_(mu)
        net.sd.copy_(sd)
        opt = torch.optim.AdamW(net.net.parameters(), lr=self.lr, weight_decay=1e-3 if hidden == 0 else 1e-2)
        states = []
        for _ in range(epochs):
            net.train()
            perm = rows[torch.randperm(len(rows), device=rows.device)]
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                err = (net(X(b)) - y[b]) ** 2
                loss = err.mean() if w is None else (w[b] * err).sum() / w[b].sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            states.append({k: v.detach().clone() for k, v in net.state_dict().items()})
        return net, states
