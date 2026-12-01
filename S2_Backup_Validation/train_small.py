import argparse
import importlib.util
from pathlib import Path
import sys
import time

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    path=Path(args.reference)/"scripts"/"train_evaluator.py"
    spec=importlib.util.spec_from_file_location("published_training",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SCALES=((25,5),)
    original=module.make_training_samples
    def generate_with_progress(*a,**kw):
        start=time.perf_counter()
        result=original(*a,**kw)
        print(a[0].name,len(result),"records generated in",round(time.perf_counter()-start,2),"s",flush=True)
        return result
    module.make_training_samples=generate_with_progress
    sys.argv=[str(path),"--base-instances","12","--samples","4800","--scenarios-per-setting","17",
              "--training-seed","2025","--epochs","35","--out",args.out]
    module.main()
