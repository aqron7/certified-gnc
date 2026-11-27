import math

import torch

from cgnc.baselines import PDController
from cgnc.dynamics import AttitudePlant, mrp_kinematics_matrix, mrp_to_quat, quat_to_mrp

torch.set_default_dtype(torch.float64)


def test_origin_is_equilibrium():
    p = AttitudePlant()
    x = torch.zeros(6)
    assert torch.allclose(p.step(x, torch.zeros(3)), x)


def test_mrp_quat_roundtrip():
    s = torch.tensor([0.1, -0.2, 0.3])
    assert torch.allclose(quat_to_mrp(mrp_to_quat(s)), s)
    assert math.isclose(mrp_to_quat(s).norm().item(), 1.0, rel_tol=1e-12)


def test_mrp_kinematics_matches_quaternion_kinematics():
    # q_dot = 1/2 q (x) [0, omega]; compare finite-difference MRP rate with B(sigma) omega / 4
    s = torch.tensor([0.2, 0.1, -0.15])
    w = torch.tensor([0.3, -0.2, 0.1])
    q = mrp_to_quat(s)
    q0, qv = q[0], q[1:]
    q_dot = torch.cat([(-0.5 * qv @ w).reshape(1), 0.5 * (q0 * w + torch.cross(qv, w, dim=0))])
    h = 1e-7
    s_fd = (quat_to_mrp(q + h * q_dot) - quat_to_mrp(q - h * q_dot)) / (2 * h)
    s_model = 0.25 * mrp_kinematics_matrix(s) @ w
    assert torch.allclose(s_fd, s_model, atol=1e-6)


def test_torque_free_energy_conserved():
    p = AttitudePlant(dt=1e-4)
    x = torch.tensor([0.0, 0.0, 0.0, 0.3, -0.2, 0.1])
    J = torch.tensor(p.inertia)
    e0 = 0.5 * (J * x[3:] ** 2).sum()
    for _ in range(2000):
        x = p.step(x, torch.zeros(3))
    e1 = 0.5 * (J * x[3:] ** 2).sum()
    assert abs(e1 - e0) / e0 < 1e-3


def test_saturation_is_enforced():
    p = AttitudePlant()
    x = torch.zeros(6)
    xn = p.step(x, torch.tensor([10.0, -10.0, 10.0]))
    J = torch.tensor(p.inertia)
    assert torch.allclose(xn[3:] * J / p.dt, torch.tensor([p.u_max, -p.u_max, p.u_max]))


def test_pd_converges_from_box_corner():
    p = AttitudePlant()
    pd = PDController()
    x0 = torch.tensor([0.4, -0.4, 0.4, 0.5, -0.5, 0.5])
    traj = p.rollout(x0, pd, steps=4000)
    assert traj[-1].norm() < 1e-3


def test_pd_lyapunov_decreases_unsaturated():
    p = AttitudePlant(dt=1e-3)
    pd = PDController()
    x = torch.tensor([0.05, -0.02, 0.03, 0.01, 0.0, -0.01])
    v0 = pd.lyapunov(x, p.inertia)
    for _ in range(100):
        x = p.step(x, pd(x))
    assert pd.lyapunov(x, p.inertia) < v0


def test_rollout_metrics_pd():
    from cgnc.eval.monte_carlo import rollout_metrics, summarize
    p = AttitudePlant()
    x0 = torch.tensor([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.1, 0.0, 0.0]])
    s = summarize(rollout_metrics(p, PDController(), x0, steps=3000))
    assert s["settled_fraction"] == 1.0 and s["effort_mean"] > 0
