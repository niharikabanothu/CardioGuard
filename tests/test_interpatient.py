import pytest

from cardioguard.data.interpatient import (
    DS1,
    DS2,
    PACED_RECORDS,
    assert_disjoint,
    split_ds1_train_val,
)


def test_ds1_ds2_sizes_and_disjointness():
    assert len(DS1) == 22
    assert len(DS2) == 22
    assert not set(DS1) & set(DS2)


def test_paced_records_excluded_from_both():
    assert not set(PACED_RECORDS) & set(DS1)
    assert not set(PACED_RECORDS) & set(DS2)


def test_val_split_is_by_patient_and_deterministic():
    tr1, va1 = split_ds1_train_val(0.15, seed=1337)
    tr2, va2 = split_ds1_train_val(0.15, seed=1337)
    assert (tr1, va1) == (tr2, va2)
    assert not set(tr1) & set(va1)
    assert sorted(tr1 + va1) == sorted(DS1)
    assert len(va1) >= 1


def test_leakage_guard_fires():
    with pytest.raises(AssertionError):
        assert_disjoint(["100", "101"], ["101"])
    assert_disjoint(DS1, DS2)  # must not raise
