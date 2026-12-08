"""Load the published Conv-CP weights directly from a Git checkout."""

from .acquisition import DATA_SCALE
from .model import load_model, predict

__all__ = ["DATA_SCALE", "load_model", "predict"]
