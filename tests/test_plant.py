import math

import torch

from crdv.plant import Corridor, CWPlant, cw_continuous, zoh

torch.set_default_dtype(torch.float64)


def test_zoh_matches_fine_euler():
    n, dt = 0.0011, 2.0
    p = CWPlant(n, dt, 1.0, 0.0)
    Ac, Bc = cw_continuous(n)
    x = torch.tensor([3.0, 10.0, -0.05, 0.02])
    u = torch.tensor([0.003, -0.004])
    y = x.clone()
    m = 20000
    for _ in range(m):
        y = y + dt / m * (Ac @ y + Bc @ u)
    assert torch.allclose(p.step(x.unsqueeze(0), u.unsqueeze(0))[0], y, atol=1e-7)


def test_cw_free_drift_is_periodic_for_closed_orbit_ic():
    # px0, vy0 = -2 n px0 gives a closed relative ellipse with period 2 pi / n
    n = 0.0011
    T = 2 * math.pi / n
    p = CWPlant(n, T / 1000, 1.0, 0.0)
    x0 = torch.tensor([[5.0, 0.0, 0.0, -2 * n * 5.0]])
    xs = p.rollout(x0, lambda x: torch.zeros(x.shape[0], 2), 1000)
    assert torch.allclose(xs[-1], x0, atol=1e-6)


def test_saturation_and_disturbance_vertices():
    p = CWPlant(0.0011, 2.0, 0.02, 1e-4)
    u = torch.tensor([[0.5, -0.5], [0.01, -0.01]])
    assert torch.allclose(p.saturate(u), torch.tensor([[0.02, -0.02], [0.01, -0.01]]))
    W = p.w_vertices()
    assert W.shape == (4, 2) and torch.allclose(W.abs(), torch.full((4, 2), 1e-4))


def test_corridor_geometry():
    c = Corridor(1.0, 30.0, 8.0)
    inside = torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.9, 0.0, 0.0, 0.0]])
    outside = torch.tensor([[1.1, 0.0, 0.0, 0.0], [0.0, -3.0, 0.0, 0.0], [0.5, 0.0, 0.2, 0.0]])
    assert c.contains(inside).all()
    assert not c.contains(outside).any()


def test_eval_rollout_metrics_shapes():
    from crdv.eval import rollout_metrics
    from crdv.lqr import LinearPolicy
    from crdv.setup import build, load
    p = build(load("configs/docking.yaml"))
    x0 = torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.1, 0.1, 0.0, 0.0]])
    m, tr = rollout_metrics(p, LinearPolicy(p.K), x0, 50, "adversarial")
    assert tr.shape == (51, 2, 4)
    assert 0.0 <= m["corridor_violations"] <= 1.0 and m["n"] == 2
