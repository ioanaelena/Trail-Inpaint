"""Runs all methods on one evaluation set and caches the predictions in results/preds_<set>.npz."""
import sys, json, argparse
import numpy as np
sys.path.insert(0, "src")
from trailinpaint.data import FrameMeta
from trailinpaint.predict import run_methods

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=0, help="use only the first n patches (smoke test)")
a = ap.parse_args()
d = np.load(f"data/{a.set}.npz")
meta = FrameMeta(**json.load(open("data/frame_meta_shift.json" if "shift" in a.set else "data/frame_meta.json")))
sl = slice(0, a.n) if a.n else slice(None)
out = run_methods(d["clean"][sl], d["observed"][sl], d["mask"][sl], meta, k=a.k, steps=a.steps, seed=a.seed)
out["seed"], out["k"], out["steps"] = a.seed, a.k, a.steps
np.savez_compressed(f"results/preds_{a.set}{'_smoke' if a.n else ''}.npz", **out)
print(a.set, "done", {k: v for k, v in out.items() if k.endswith("version") or k.endswith("seconds")})
