"""Data subpackage.

Only the torch-free pieces are re-exported here so that ``cardioguard.data.aami``
and the split definitions can be imported (and unit-tested) without pulling in
torch. Import :mod:`cardioguard.data.dataset` explicitly when you need the
torch ``Dataset``.
"""

from cardioguard.data.aami import AAMI_CLASSES, AAMI_INDEX, symbol_to_aami, symbol_to_index
from cardioguard.data.interpatient import (
    ALL_RECORDS,
    DS1,
    DS2,
    PACED_RECORDS,
    assert_disjoint,
    split_ds1_train_val,
)

__all__ = [
    "AAMI_CLASSES",
    "AAMI_INDEX",
    "symbol_to_aami",
    "symbol_to_index",
    "ALL_RECORDS",
    "DS1",
    "DS2",
    "PACED_RECORDS",
    "assert_disjoint",
    "split_ds1_train_val",
]
