import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = os.environ.copy()
env["PYTHONPATH"] = str(root / "reference" / "src") + os.pathsep + env.get("PYTHONPATH", "")
for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    env[name] = "1"
if len(sys.argv) != 2:
    raise SystemExit("Usage: python rerun.py OUTPUT_DIRECTORY")
subprocess.run([sys.executable, str(root / "time_preparation.py"), "--out", sys.argv[1]], env=env, check=True)
