"""Neural docking controller: LQR prior plus a ReLU residual, smoothly bounded by u_max."""
from __future__ import annotations

import torch
from torch import nn


def mlp(nin: int, hidden, nout: int) -> nn.Sequential:
    layers, d = [], nin
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, nout))
    return nn.Sequential(*layers)


class NeuralController(nn.Module):
    """pi(x) = u_max tanh((K x + net(z) - net(0)) / u_max),  z = x / scale.

    pi(0) = 0 exactly and |pi_i| < u_max. Traceable by auto_LiRPA (Linear, ReLU, Tanh only).
    """

    def __init__(self, K: torch.Tensor, scale: torch.Tensor, u_max: float, hidden=(32, 32)):
        super().__init__()
        self.register_buffer("K", K.detach().clone().float())
        self.register_buffer("scale", scale.detach().clone().float())
        self.u_max = u_max
        self.hidden = tuple(hidden)
        self.net = mlp(K.shape[1], hidden, K.shape[0])
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.float()  # trained in float32 regardless of the default dtype; .double() to verify

    def forward(self, x):
        z = x / self.scale
        r = self.net(z) - self.net(torch.zeros_like(z[:1]))
        return self.u_max * torch.tanh((x @ self.K.T + r) / self.u_max)


def save_controller(path, pi: NeuralController, extra: dict | None = None):
    torch.save({"K": pi.K, "scale": pi.scale, "u_max": pi.u_max, "hidden": pi.hidden,
                "state": pi.state_dict(), **(extra or {})}, path)


def load_controller(path) -> NeuralController:
    ck = torch.load(path, weights_only=False)
    pi = NeuralController(ck["K"], ck["scale"], ck["u_max"], ck["hidden"])
    pi.load_state_dict(ck["state"])
    return pi
