"""Frozen Conv-CP teacher P for native-grid acceleration denoising."""

from .model import ACCELERATION_SCALE, TeacherP, load_model

__all__ = ["ACCELERATION_SCALE", "TeacherP", "load_model"]
