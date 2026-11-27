"""Verifier sanity checks on a 2-D linear system where the answer is known in closed form."""
import torch
from torch import nn

from cgnc.verify.bisect import certify_max_level
from cgnc.verify.crown import verify_level

torch.set_default_dtype(torch.float64)

DT = 0.1
A = torch.tensor([[1.0, DT], [-DT * 1.0, 1.0 - DT * 0.8]])  # damped oscillator, forward Euler


def lyap_P(A, Q, n=4000):
    P = torch.zeros_like(Q)
    M = torch.eye(2)
    for _ in range(n):
        P = P + M.T @ Q @ M
        M = A @ M
    return P  # solves A^T P A - P = -Q


P = lyap_P(A, torch.eye(2))


class Lin(nn.Module):
    def forward(self, x):
        return x @ A.T


class Quad(nn.Module):
    def forward(self, x):
        y = x @ P
        return (y * x).sum(-1)


LO, HI = -torch.ones(2), torch.ones(2)
# largest level set of x^T P x contained in the unit box: rho* = min_i 1 / (P^-1)_ii
RHO_STAR = float((1 / torch.linalg.inv(P).diagonal()).min())


def test_level_inside_box_verifies():
    r = verify_level(Lin(), Quad(), LO, HI, 0.8 * RHO_STAR, kappa=0.001, n_samples=20000)
    assert r.ok, r.status


def test_large_level_fails():
    r = verify_level(Lin(), Quad(), LO, HI, 4 * RHO_STAR, kappa=0.001, n_samples=20000)
    assert not r.ok


def test_bisection_close_to_closed_form():
    best, _ = certify_max_level(Lin(), Quad(), LO, HI, iters=8, rho_hi=4 * RHO_STAR,
                                log=lambda s: None, kappa=0.001, n_samples=20000)
    assert 0.8 * RHO_STAR <= best <= 2 * RHO_STAR


def test_quadratic_decrease_identity_on_attitude():
    """D(x) - x^T Q x equals V(g(x)) - (1 - kappa) V(x) exactly (Q = I)."""
    from cgnc.baselines.quadratic import LinearPolicy, QuadraticV, dlyap, linear_plant, pd_gain
    from cgnc.dynamics import AttitudePlant
    from cgnc.verify.crown import ClosedLoop, QuadraticDecrease

    p = AttitudePlant()
    Ac, Bc = linear_plant(p.inertia, p.dt)
    K = pd_gain(0.6, 1.0)
    A = torch.eye(6) + p.dt * (Ac + Bc @ K)
    P = dlyap(A, torch.eye(6))
    step = ClosedLoop(p, LinearPolicy(K)).double()
    V = QuadraticV(P)
    kappa = 0.001
    D = QuadraticDecrease(step, A, P, kappa)
    x = (torch.rand(1000, 6) - 0.5) * torch.tensor([0.8, 0.8, 0.8, 1.0, 1.0, 1.0])
    lhs = D(x).squeeze(-1) - (x * x).sum(-1)
    rhs = V(step(x)) - (1 - kappa) * V(x)
    assert torch.allclose(lhs, rhs, atol=1e-10)


def test_dlyap_solves_lyapunov_equation():
    from cgnc.baselines.quadratic import dlyap
    Q = torch.eye(2)
    P2 = dlyap(A, Q)
    assert torch.allclose(A.T @ P2 @ A - P2, -Q, atol=1e-9)
