import torch
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

from cgnc.baselines.quadratic import LinearPolicy, pd_gain
from cgnc.dynamics import AttitudePlant
from cgnc.models.controller import NeuralController, warm_start
from cgnc.models.lyapunov import NeuralLyapunov
from cgnc.verify.crown import CertificateModule, ClosedLoop

torch.manual_seed(0)
HI = torch.tensor([0.4, 0.4, 0.4, 0.5, 0.5, 0.5], dtype=torch.float32)
LO = -HI


def rand_box(n):
    return LO + (HI - LO) * torch.rand(n, 6)


def test_controller_zero_and_bounded():
    pi = NeuralController(u_max=0.1)
    assert torch.allclose(pi(torch.zeros(1, 6)), torch.zeros(1, 3))
    x = 10 * rand_box(1000)
    assert (pi(x).abs() <= 0.1).all()


def test_lyapunov_positive_definite():
    V = NeuralLyapunov(eps=0.01, scale=HI)
    assert torch.allclose(V(torch.zeros(1, 6)), torch.zeros(1), atol=1e-7)
    x = rand_box(2000)
    z = x / HI
    assert (V(x) >= 0.01 * (z * z).sum(-1) - 1e-6).all()


def test_warm_start_fits_pd():
    pi = NeuralController(u_max=0.1).float()
    pd = LinearPolicy(pd_gain(0.6, 1.0)).float()
    mse = warm_start(pi, pd, LO, HI, steps=600)
    assert mse < 1e-4


def test_models_trace_through_auto_lirpa():
    plant = AttitudePlant()
    pi, V = NeuralController().double(), NeuralLyapunov().double()
    cert = CertificateModule(ClosedLoop(plant, pi), V, 0.001).double()
    x = torch.zeros(4, 6, dtype=torch.float64)
    bm = BoundedModule(cert, x, verbose=False)
    l, u = LO.double().expand(4, 6) * 0.1, HI.double().expand(4, 6) * 0.1
    lb, ub = bm.compute_bounds(x=(BoundedTensor(x, PerturbationLpNorm(x_L=l, x_U=u)),),
                               method="CROWN")
    out = cert(x)
    assert (lb <= out + 1e-9).all() and (out <= ub + 1e-9).all()


def test_local_quadratic_lyapunov_is_exact_near_origin():
    P0 = torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0]))
    V = NeuralLyapunov(eps=0.01, scale=HI, P0=P0, local=True).double().freeze()
    x = 1e-4 * rand_box(100).double()
    z = x / HI.double()
    P0 = P0.double()
    quad = ((x @ P0) * x).sum(-1) + 0.01 * (z * z).sum(-1)
    assert torch.allclose(V(x), quad, rtol=1e-4, atol=1e-12)
    assert (V(rand_box(500).double()) >= 0).all()
