from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import numpy as np


def final_window_indices(index_metadata: Iterable[dict[str, int]]) -> list[int]:
    last_by_unit: OrderedDict[int, int] = OrderedDict()
    for idx, item in enumerate(index_metadata):
        last_by_unit[int(item["unit"])] = idx
    return list(last_by_unit.values())


def apply_linear_calibration(values: np.ndarray, coefficient: float, intercept: float) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32) * coefficient) + intercept
