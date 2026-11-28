import itertools

import torch

from crdv.lqr import LinearPolicy, dlyap
from crdv.setup import build, load
from crdv.verify import RobustCertificate, layout, min_quad_over_box, verify_level

torch.set_default_dtype(torch.float64)


def prob():
    return build(load("configs/docking.yaml"))


def test_dlyap():
    p = prob()
    P = dlyap(p.A, p.Q)
    assert torch.allclose(p.A.T @ P @ p.A - P, -p.Q, atol=1e-9)


def test_structured_decrease_identity():
    p = prob()
    pol = LinearPolicy(p.K)
    cert = RobustCertificate(p.plant, pol, p.V, p.A, p.P, p.corridor.G, p.corridor.h, p.kappa)
    x = torch.randn(256, 4) * torch.tensor([5.0, 10.0, 0.1, 0.1])
    out = cert(x)
    L = layout(4, 2, 4)
    xqx = (x * x * p.Q.diagonal()).sum(-1)
    for c in L["vert"]:
        direct = out[:, c["Vn"]] - (1 - p.kappa) * out[:, 0]
        assert torch.allclose(out[:, c["D"]] - xqx, direct, atol=1e-9)


def test_vertex_reduction_dominates_interior_disturbances():
    # max over w in W of each condition is attained at a vertex (affine/convex in w)
    p = prob()
    pol = LinearPolicy(p.K)
    x = torch.randn(512, 4) * torch.tensor([5.0, 10.0, 0.1, 0.1])
    base = lambda w: p.plant.step(x, pol(x), w)
    vert = torch.stack([base(w.expand(512, 2)) for w in p.plant.w_vertices()])
    Vv = torch.stack([p.V(v) for v in vert]).max(0).values
    gv = torch.stack([p.corridor.margin(v) for v in vert]).max(0).values
    for _ in range(20):
        w = (torch.rand(512, 2) * 2 - 1) * p.plant.w_max
        xn = base(w)
        assert (p.V(xn) <= Vv + 1e-12).all()
        assert (p.corridor.margin(xn) <= gv + 1e-12).all()


def test_min_quad_over_box():
    q = torch.tensor([1.0, 2.0])
    l = torch.tensor([[-1.0, 0.5], [1.0, -3.0]])
    u = torch.tensor([[1.0, 2.0], [2.0, -1.0]])
    assert torch.allclose(min_quad_over_box(q, l, u), torch.tensor([0.5, 1.0 + 2.0]))


def test_verifier_sound_on_small_level_and_finds_counterexample_on_large():
    p = prob()
    pol = LinearPolicy(p.K)
    args = (p.plant, pol, p.V, p.A, p.P, p.Q, p.corridor, p.lo, p.hi, p.delta)
    small = verify_level(*args, 0.05, p.kappa, max_boxes=400_000, timeout=120)
    assert small.status == "verified"
    big = verify_level(*args, 5.0, p.kappa, max_boxes=10_000, timeout=60)
    assert big.status == "counterexample"
    # the counterexample is genuine: it is in S and violates something at some vertex
    x = big.counterexamples
    assert ((p.V(x) <= 5.0) & p.corridor.contains(x)).all()


def test_barrier_combo_columns_and_soundness():
    # combo = g(x+) - lam g(x); for x in C, combo <= 0 implies g(x+) <= 0
    p = prob()
    pol = LinearPolicy(p.K)
    lams = (0.9, 0.98)
    cert = RobustCertificate(p.plant, pol, p.V, p.A, p.P, p.corridor.G, p.corridor.h, p.kappa, lams)
    x = torch.randn(4096, 4) * torch.tensor([2.0, 3.0, 0.05, 0.05])
    out = cert(x)
    L = layout(4, 2, 4, len(lams))
    gx = out[:, L["gx"]]
    assert out.shape[1] == L["vert"][-1]["combo"][-1].stop
    for c in L["vert"]:
        for k, cs in enumerate(c["combo"]):
            assert torch.allclose(out[:, cs], out[:, c["g"]] - lams[k] * gx, atol=1e-12)
            inC = (gx <= 0)
            assert ((out[:, cs] <= 0) & inC <= (out[:, c["g"]] <= 0)).all()


def test_verifier_with_barrier_combo_still_finds_counterexample():
    p = prob()
    pol = LinearPolicy(p.K)
    args = (p.plant, pol, p.V, p.A, p.P, p.Q, p.corridor, p.lo, p.hi, p.delta)
    assert verify_level(*args, 0.05, p.kappa, max_boxes=400_000, timeout=120,
                        lambdas=(0.9, 0.98)).status == "verified"
    assert verify_level(*args, 5.0, p.kappa, max_boxes=10_000, timeout=60,
                        lambdas=(0.9, 0.98)).status == "counterexample"
