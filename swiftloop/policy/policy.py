from .features import features
from .predictor import Predictor


class FreezingPolicy:
    def __init__(self, predictor, tau):
        self.predictor = predictor
        self.tau = tau

    @classmethod
    def load(cls, path, tau, device="cuda"):
        return cls(Predictor.load(path, device), tau)

    def with_threshold(self, tau):
        return FreezingPolicy(self.predictor, tau)

    def scores(self, h, h_prev=None):
        return self.predictor(features(h, h_prev))

    def __call__(self, h, h_prev=None):
        return self.scores(h, h_prev) >= self.tau
