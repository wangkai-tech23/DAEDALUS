"""Backward-compatible dataset import path.

The maintained SID-Set implementation lives in ``utils.SID_Set``. This thin
wrapper prevents older experiment commands from importing the obsolete
stage-based dataset implementation.
"""

from .SID_Set import CustomDataset, collate_fn

__all__ = ["CustomDataset", "collate_fn"]
