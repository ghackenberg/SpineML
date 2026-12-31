"""Ermittelt Workergrenzen aus dem Rechner und der verwendeten Prozessbibliothek."""

import os


def logical_cpu_count():
    return max(1, os.cpu_count() or 1)


def process_pool_worker_limit():
    count = logical_cpu_count()
    # ProcessPoolExecutor erlaubt unter Windows höchstens 61 Worker.
    if os.name == "nt":
        return min(count, 61)
    return count
