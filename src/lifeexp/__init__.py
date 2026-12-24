"""Country-level life expectancy regression."""

import os

# Datasets here are tiny: one OpenMP thread per core makes boosting several times slower.
# Takes effect only if set before scikit-learn is imported; an explicit value wins.
os.environ.setdefault("OMP_NUM_THREADS", "4")
