from cardioguard.data.aami import (
    AAMI_CLASSES,
    AAMI_INDEX,
    SYMBOL_TO_AAMI,
    symbol_to_aami,
    symbol_to_index,
)


def test_five_classes_in_canonical_order():
    assert AAMI_CLASSES == ["N", "S", "V", "F", "Q"]
    assert AAMI_INDEX == {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}


def test_known_symbol_groupings():
    # bundle-branch blocks are still class N under AAMI EC57
    for sym in ("N", "L", "R", "e", "j"):
        assert symbol_to_aami(sym) == "N"
    for sym in ("A", "a", "J", "S"):
        assert symbol_to_aami(sym) == "S"
    for sym in ("V", "E"):
        assert symbol_to_aami(sym) == "V"
    assert symbol_to_aami("F") == "F"
    for sym in ("/", "f", "Q"):
        assert symbol_to_aami(sym) == "Q"


def test_non_beat_annotations_are_dropped():
    for sym in ("+", "~", "|", "[", "]", "!", "x"):
        assert symbol_to_aami(sym) is None
        assert symbol_to_index(sym) is None


def test_every_mapped_class_is_valid():
    assert set(SYMBOL_TO_AAMI.values()) <= set(AAMI_CLASSES)
