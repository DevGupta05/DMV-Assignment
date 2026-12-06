"""Run both assignment topics with YOUR roll number and save console logs.
Usage:  python run_all.py --roll 2023IT1234     (digits only are used for the seed)"""
import argparse, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--roll", required=True, help="University roll number (used as random seed)")
a = ap.parse_args()
seed = re.sub(r"\D", "", a.roll)
seed = str(int(seed) % (2**32)) if seed else seed
if not seed:
    sys.exit("Roll number must contain at least one digit")
env = {**os.environ, "ROLL_NO": seed}
for script, out in [("topic28_conviction_rate.py", "output/topic28"),
                    ("topic29_case_pendency.py", "output/topic29")]:
    os.makedirs(out, exist_ok=True)
    print(f"Running {script} with np.random.seed({seed}) ...")
    with open(f"{out}/console.txt", "w") as log:
        r = subprocess.run([sys.executable, script], env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"{script} failed - see {out}/console.txt")
print("Done. Outputs in ./output/")
