"""Verify SegMAN's CUDA kernels and, optionally, one full mixed-precision update."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def smoke_kernels():
    from natten.functional import na2d_av, na2d_qk
    from src._segman_upstream.encoder import SelectiveScanOflex

    qkv = [torch.randn(1, 2, 12, 16, 32, device="cuda", dtype=torch.float16, requires_grad=True)
           for _ in range(3)]
    rpb = torch.zeros(2, 13, 13, device="cuda", dtype=torch.float16, requires_grad=True)
    attention = na2d_qk(qkv[0], qkv[1], kernel_size=7, rpb=rpb)
    na_loss = na2d_av(attention.softmax(-1), qkv[2], kernel_size=7).float().square().mean()
    na_loss.backward()
    if not all(torch.isfinite(x.grad).all().item() for x in (*qkv, rpb)):
        raise FloatingPointError("Non-finite FP16 NATTEN gradients")

    u = torch.randn(1, 32, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    delta = torch.full_like(u, 0.1, requires_grad=True)
    a = -torch.ones(32, 1, device="cuda")
    b = c = torch.ones(1, 4, 1, 64, device="cuda", dtype=torch.float16)
    d = torch.ones(32, device="cuda")
    bias = torch.zeros_like(d)
    y = SelectiveScanOflex.apply(u, delta, a, b, c, d, bias, True, 1, 1, True)
    y.float().square().mean().backward()
    if not all(torch.isfinite(x.grad).all().item() for x in (u, delta)):
        raise FloatingPointError("Non-finite FP16 Selective Scan Oflex gradients")
    print("FP16 NATTEN and Oflex forward/backward passed on", torch.cuda.get_device_name())


def smoke_model():
    from src.models import build_model
    from src.train import make_optimizer
    from src.utils import ROOT, load_yaml

    cfg = load_yaml(ROOT / "configs/models/segman_s.yaml")
    model = build_model(cfg).cuda().train()
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(1, 3, 256, 320, device="cuda")
    labels = torch.randint(19, (1, 256, 320), device="cuda")
    labels[:, :16] = 255
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model.compute_loss(images, labels)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite SegMAN-S loss in mixed precision")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = model.predict_logits(images[..., :239, :301])
    if logits.shape != (1, 19, 239, 301) or not torch.isfinite(logits).all().item():
        raise RuntimeError(f"Invalid SegMAN-S eval output: {tuple(logits.shape)}")
    print(f"Cityscapes weights, 19-class output, batch 1 and padding passed. Loss {loss.item():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels-only", action="store_true")
    args = parser.parse_args()
    smoke_kernels()
    if not args.kernels_only:
        smoke_model()
