import torch

from crdv.setup import build, load
from crdv.train import train


def test_train_smoke(tmp_path):
    cfg = load("configs/docking.yaml")
    cfg["train"].update(steps=30, batch=512, check_every=10, check_points=2000, pgd_points=128,
                        pgd_steps=2, hidden=[8])
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        pi, rho = train(cfg, str(tmp_path / "n.pt"), str(tmp_path / "log.csv"))
    finally:
        torch.set_default_dtype(old)
    x = torch.randn(64, 4, dtype=torch.float32)
    assert torch.isfinite(pi(x)).all()
    assert rho >= cfg["train"]["rho_start"]
    assert (tmp_path / "n.pt").exists()
