import yaml

from cgnc.train.train import train


def test_smoke_training_reduces_loss(tmp_path):
    cfg = yaml.safe_load(open("configs/attitude.yaml"))
    cfg["sigma_box"], cfg["omega_box"] = 0.2, 0.25
    cfg["controller"]["hidden"] = [16, 16]
    cfg["lyapunov"]["hidden"] = [16, 16]
    _, _, hist = train(cfg, steps=200, batch=512, warm_steps=200, log_every=20,
                       name="smoke", out_dir=str(tmp_path))
    first = hist[0]["dec"] + 10 * hist[0]["inv"]
    last = hist[-1]["dec"] + 10 * hist[-1]["inv"]
    assert last < first
