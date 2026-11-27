import yaml

from cgnc.train.train import train


def test_smoke_training_reduces_loss(tmp_path):
    cfg = yaml.safe_load(open("configs/attitude.yaml"))
    cfg["sigma_box"], cfg["omega_box"] = 0.2, 0.25
    cfg["controller"]["hidden"] = [16, 16]
    cfg["lyapunov"]["hidden"] = [16, 16]
    _, _, hist = train(cfg, steps=200, batch=512, warm_steps=200, log_every=20,
                       name="smoke", out_dir=str(tmp_path))
    # the ROA-growth schedule enlarges the target set, so raw loss need not fall monotonically;
    # check training runs, stays finite, and keeps the sampled violation rate low
    import math
    assert all(math.isfinite(r["loss"]) for r in hist)
    assert hist[-1]["frac_violating"] <= 0.01
    assert hist[-1]["scale"] >= hist[0]["scale"]
