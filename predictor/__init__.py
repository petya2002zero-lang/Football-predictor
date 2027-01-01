import os

# The matrices here are small: one thread each is fastest, and the test runs countries in parallel.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
