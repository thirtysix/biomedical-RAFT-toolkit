"""Run the frozen eval11k analyze.py on arms it does not list (v3 retrains), unchanged otherwise.

analyze.py is frozen with PREREGISTRATION.md and hard-codes ARMS / PRIMARY_PAIRS; this wrapper
only swaps those two lists. Usage:
  venv/bin/python scripts/evaluation/eval11k/score_arms.py --arms base,pilot5k --pair pilot5k:base -- \
      --pred_dir evaluation_results/v3/pilot5k/raw --out evaluation_results/v3/pilot5k/scored \
      --subset evaluation_results/eval11k_inputs/subset1k_idx.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True, help="comma list, in report order")
ap.add_argument("--pair", action="append", default=[], help="x:y primary pair (x minus y)")
a, rest = ap.parse_known_args()
analyze.ARMS = a.arms.split(",")
analyze.PRIMARY_PAIRS = [tuple(p.split(":")) for p in a.pair]
sys.argv = [sys.argv[0]] + [x for x in rest if x != "--"]
analyze.main()
