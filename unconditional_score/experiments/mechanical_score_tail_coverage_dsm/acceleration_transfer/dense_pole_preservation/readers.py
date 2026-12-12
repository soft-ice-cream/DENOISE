"""Two blind readers of the same complex single-channel measured FRF."""
import importlib.util
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "direct_frf_modal"))
import solver as reference


@lru_cache(maxsize=1)
def extended_reader():
    """An isolated module instance; reference.archived retains its original order grid."""
    spec = importlib.util.spec_from_file_location("extended_direct_frf_solver", reference.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.archived is reference.archived or module.archived.ORDERS != list(range(2,25,2)):
        raise RuntimeError("Original FRF implementation or order range changed")
    module.archived.ORDERS = list(range(2,37,2))
    return module


def longest_consecutive(orders):
    """Count successive even orders. Merged fragments separated by a gap count separately."""
    previous = None
    longest = current = 0
    for order in map(int, orders.split(",")):
        current = current + 1 if previous is not None and order == previous + 2 else 1
        longest = max(current, longest)
        previous = order
    return longest


def fit(freq, h, reader):
    """Original fit, augmented only by the longest consecutive member count per estimated pole."""
    if reader == "R0":
        module = reference
    elif reader == "R1":
        module = extended_reader()
    else:
        raise ValueError(f"Unknown reader: {reader}")
    result = module.fit_frf(freq,h)
    result["support"] = np.array([longest_consecutive(c["orders"]) for c in result["chains"]],dtype=int)
    return result
