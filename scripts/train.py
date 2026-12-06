"""Trains either the conditional diffusion model or the deterministic U-Net baseline on random patches
from the training region, with fresh synthetic trails every batch."""
import sys, json, time, argparse, hashlib
import numpy as np, torch
sys.path.insert(0, "src")
from trailinpaint.data import load_frame, random_patches, Normalizer
from trailinpaint.pipeline import make_example, to_tensors
from trailinpaint.unet import UNet
from trailinpaint.diffusion import ConditionalDiffusion

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["diffusion", "unet"], required=True)
ap.add_argument("--frame", default="data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits")
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--ch", default="16,32,64")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_minutes", type=float, default=1e9)
a = ap.parse_args()
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
data, _, meta = load_frame(a.frame)
norm = Normalizer(meta.sigma)
ch = tuple(int(c) for c in a.ch.split(","))
net = UNet(3 if a.model == "diffusion" else 2, 1, ch, time_emb=(a.model == "diffusion"))
diff = ConditionalDiffusion(net) if a.model == "diffusion" else None
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
cfg = vars(a) | {"ch": ch, "normalizer": {"a": norm.a, "b": norm.b}}
version = a.model + "-" + hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]
log = open(f"results/train_{a.model}.csv", "w"); log.write("step,loss,minutes\n")
t0 = time.time(); run = 0.0
for step in range(1, a.steps + 1):
    clean = random_patches(data, "train", a.batch, rng)
    ex = [make_example(c, rng, meta) for c in clean]
    x0, y, m, _ = to_tensors(clean, np.stack([e[0] for e in ex]), np.stack([e[1] for e in ex]), norm)
    if diff is not None:
        loss = diff.loss(x0, y, m)
    else:
        pred = net(torch.cat([y, m], 1))
        w = m + 0.05 * (1 - m)
        loss = ((pred - x0).abs() * w).sum() / w.sum()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad():
        for k, v in net.state_dict().items():
            ema[k].mul_(0.999).add_(v.detach(), alpha=0.001) if v.dtype.is_floating_point else ema[k].copy_(v)
    run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    mins = (time.time() - t0) / 60
    if step % 50 == 0:
        log.write(f"{step},{run:.5f},{mins:.2f}\n"); log.flush()
    if step % 500 == 0 or step == a.steps or mins > a.max_minutes:
        torch.save({"ema": ema, "config": cfg, "version": version, "step": step}, f"checkpoints/{a.model}.pt")
        print(f"step {step} loss {run:.4f} {mins:.1f} min", flush=True)
    if mins > a.max_minutes:
        break
print("done", version)
