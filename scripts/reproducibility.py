"""Checks that the full-frame run is reproducible: same seed -> bit-identical output, other seed -> different
samples. Needs the three full_frame.py runs from run_all.sh. Writes results/reproducibility.json."""
import json

runs = {"seed0_run1": "results/inpainted_frame.json", "seed0_run2": "results/inpainted_frame_repeat.json",
        "seed1": "results/inpainted_frame_seed1.json"}
md5 = {k: json.load(open(v))["sci_md5"] for k, v in runs.items()}
out = {"md5": md5, "same_seed_identical": md5["seed0_run1"] == md5["seed0_run2"],
       "different_seed_differs": md5["seed0_run1"] != md5["seed1"]}
json.dump(out, open("results/reproducibility.json", "w"), indent=2)
print(json.dumps(out, indent=1))
