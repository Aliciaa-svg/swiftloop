import numpy as np

DEFAULT_ETA = 0.5


def _weighted_quantile(x, w, q):
    order = np.argsort(x)
    x, w = x[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cdf, x))


class ThresholdSelector:
    def __init__(self, n=14, shares=(0.2, 0.5, 0.7, 0.85, 0.95), margin=0.25, extend_by=4, eta=DEFAULT_ETA):
        self.n = n
        self.shares = shares
        self.margin = margin
        self.extend_by = extend_by
        self.eta = eta

    def first_crossing(self, scores, valid=None, weights=None):
        best = np.where(valid, scores, -np.inf) if valid is not None else scores
        best = best.max(1).reshape(-1)
        w = np.ones_like(best) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        keep = np.isfinite(best)
        best, w = best[keep], w[keep]
        return {s: _weighted_quantile(best, w, 1.0 - s) for s in self.shares}

    def grid(self, scores, valid=None, weights=None):
        taus = list(self.first_crossing(scores, valid, weights).values())
        hi, lo = max(taus), min(taus)
        ext = self.margin * (hi - lo)
        return [float(t) for t in np.linspace(hi + ext, lo - ext, self.n)]

    def extend(self, grid, side="lo"):
        g = sorted(grid, reverse=True)
        step = (g[0] - g[-1]) / max(len(g) - 1, 1)
        k = range(1, self.extend_by + 1)
        more = [g[-1] - step * i for i in k] if side == "lo" else [g[0] + step * i for i in k]
        return sorted(g + more, reverse=True)

    def select(self, results, dense_acc, eta=None):
        eta = self.eta if eta is None else eta
        ok = [r for r in results if r["acc"] >= dense_acc - eta / 100.0 - 1e-12]
        if ok:
            return {**min(ok, key=lambda r: r["cost"]), "eta": eta, "fallback": False}
        return {**max(results, key=lambda r: r["acc"]), "eta": eta, "fallback": True}

    @staticmethod
    def needs_extension(results, choice):
        if choice["fallback"]:
            return "hi"
        if choice["tau"] == min(r["tau"] for r in results):
            return "lo"
        return None
