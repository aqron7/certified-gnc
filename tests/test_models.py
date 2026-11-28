import torch

from crdv.models import NeuralController, load_controller, save_controller


def test_controller_zero_and_bounds(tmp_path):
    torch.manual_seed(0)
    f = torch.float32
    K = torch.randn(2, 4, dtype=f)
    pi = NeuralController(K, torch.ones(4, dtype=f), 0.02, (16, 16)).to(f)
    for p in pi.net.parameters():
        torch.nn.init.normal_(p)
    assert torch.allclose(pi(torch.zeros(1, 4, dtype=f)), torch.zeros(1, 2, dtype=f), atol=1e-7)
    x = torch.randn(1000, 4, dtype=f) * 100
    assert (pi(x).abs() <= 0.02).all()
    save_controller(tmp_path / "c.pt", pi)
    pi2 = load_controller(tmp_path / "c.pt")
    assert torch.allclose(pi(x), pi2(x))


def test_controller_traces_with_auto_lirpa():
    from auto_LiRPA import BoundedModule, BoundedTensor
    from auto_LiRPA.perturbations import PerturbationLpNorm
    pi = NeuralController(torch.randn(2, 4, dtype=torch.float32), torch.ones(4), 0.02, (8,)).double()
    bm = BoundedModule(pi, torch.zeros(1, 4, dtype=torch.float64), verbose=False)
    x = torch.zeros(1, 4, dtype=torch.float64)
    ptb = PerturbationLpNorm(x_L=x - 0.1, x_U=x + 0.1)
    lb, ub = bm.compute_bounds(x=(BoundedTensor(x, ptb),), method="CROWN")
    assert (lb <= pi(x) + 1e-9).all() and (ub >= pi(x) - 1e-9).all()
