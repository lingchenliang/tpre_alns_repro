import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--mode",choices=["train","score","summarize","stress"],required=True)
p.add_argument("--out",required=True)
p.add_argument("--checkpoint",default=str(root/"training"/"twin_branch_evaluator.pt"))
args=p.parse_args()
env=os.environ.copy()
env.update(PYTHONPATH=str(root/"reference"/"src")+os.pathsep+env.get("PYTHONPATH",""),
           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
if args.mode=="train":
    command=["train_small.py","--reference",str(root/"reference"),"--out",args.out]
elif args.mode=="score":
    command=["validate_backups.py","--checkpoint",args.checkpoint,"--out",args.out]
elif args.mode=="stress":
    command=["stress_validation.py","--primary",str(root/"reported"),"--checkpoint",args.checkpoint,"--out",args.out]
else:
    command=["summarize.py",args.out]
subprocess.run([sys.executable,str(root/command[0]),*command[1:]],env=env,check=True)
