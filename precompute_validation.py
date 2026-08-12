"""Precompute the 300-simulation validation battery and the missing-data
stress test, using the real estimator in model.py, and cache the results to
disk so the public Streamlit demo loads instantly instead of re-running
~300 regressions on every cold start.

Run this whenever generate_data.py or model.py changes:

    python3 precompute_validation.py

app.py loads validation_cache.pkl if present; if it is missing (e.g. a
fresh clone before running this script), it falls back to computing the
battery live via st.cache_resource, which is slower but still correct.
"""

from __future__ import annotations

import pickle
from datetime import datetime, timezone

from model import run_full_validation, run_missing_data_stress_test

CACHE_PATH = "validation_cache.pkl"
N_PER_GROUP = 100
N_MISSING_DATA = 30


def main():
    print(f"Running {N_PER_GROUP * 3} validation simulations (positive / opposite / null)...")
    validation = run_full_validation(n_per_group=N_PER_GROUP)
    for name, group in validation.items():
        print(f"  {name}: {group['summary']}")

    print(f"Running missing-data stress test ({N_MISSING_DATA} patients, complete vs 15% missing)...")
    missing_data = run_missing_data_stress_test(n=N_MISSING_DATA)
    print(f"  {missing_data}")

    cache = {
        "validation": validation,
        "missing_data": missing_data,
        "n_per_group": N_PER_GROUP,
        "n_missing_data": N_MISSING_DATA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(cache, f)
    print(f"Saved cache to {CACHE_PATH}")


if __name__ == "__main__":
    main()
