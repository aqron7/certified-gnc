"""Neural controller pi(x) -> u. Contract (SPEC.md 4.2):
- Input (..., 6), output (..., 3), pi(0) = 0 exactly (subtract the network's value at 0).
- Output is scaled by u_max * tanh(.) so it never exceeds saturation; the plant still clamps.
- ReLU MLP only (verifier-friendly). Default hidden [32, 32].
- Optional warm start: fit to the PD baseline by regression before Lyapunov training.
"""
from __future__ import annotations

import torch
from torch import nn


class NeuralController(nn.Module):
    def __init__(self, hidden=(32, 32), u_max: float = 0.1, nx: int = 6, nu: int = 3):
        super().__init__()
        raise NotImplementedError("Prompt 3 in PROMPTS.md")
