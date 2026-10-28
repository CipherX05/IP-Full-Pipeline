"""OURS (not upstream code). Standalone script: runs upstream's predictor.py (Macrel AMP probability) inside a separate virtual environment.

Why: Macrel's pickled model (AMP.pkl.gz, a scikit-learn random forest) cannot be loaded by scikit-learn 1.8 ("node array from the pickle has an
incompatible dtype"); scikit-learn 1.2.2 loads it. Setting AMPTOOLS_PYTHON to that venv's python.exe makes
evaluation_service.macrel_predict call this script instead of importing predictor.py in-process.

Protocol: JSON on stdin {"seqs": [...], "model_path": "..."}  ->  JSON list of floats on stdout (P(AMP) per sequence). Warnings go to stderr.
Uses only predictor.py (upstream), macrel, pandas, numpy and scikit-learn: nothing from this project.
"""
import gzip
import json
import os
import pickle
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    req = json.loads(sys.stdin.read())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from predictor import macrel_predictor  # upstream's file, same folder

        with gzip.open(req["model_path"], "rb") as f:
            model = pickle.load(f)
        scores = macrel_predictor(req["seqs"], model)
    sys.stdout.write(json.dumps([float(s) for s in scores]))


if __name__ == "__main__":
    main()
