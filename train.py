"""Run the training pipeline, one stage at a time:

    python train.py features    Choose the features (about 20 minutes)
    python train.py baselines   Score ordinary Bayesian networks, for comparison
    python train.py model       Build the main model and save it to models/final.json
    python train.py test        Score the test data (runs once)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from mets.training.stages import STAGES

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    STAGES[parser.parse_args().stage]()


if __name__ == "__main__":
    # pgmpy breaks ties in Python's set order, which changes from run to run unless the hash
    # seed is fixed. That must happen before Python starts, so run this script again with it.
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.run([sys.executable, *sys.argv],
                                env={**os.environ, "PYTHONHASHSEED": "0"}).returncode)
    main()
