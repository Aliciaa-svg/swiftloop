import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, d_in, hidden=0):
        super().__init__()
        self.hidden = hidden
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.net = nn.Linear(d_in, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    @property
    def d_in(self):
        return self.mu.numel()

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            return self.net((z.float() - self.mu) / self.sd).squeeze(-1)

    def save(self, path, **meta):
        torch.save({"d_in": self.d_in, "hidden": self.hidden, "state": self.state_dict(), "meta": meta}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        ck = torch.load(path, map_location="cpu")
        net = cls(ck["d_in"], ck["hidden"])
        net.load_state_dict(ck["state"])
        net.meta = ck.get("meta", {})
        return net.to(device).eval()
