import pytest

from src.search_thresholds import validate_thresholds


def test_validate_thresholds_rejects_empty_list():
    with pytest.raises(ValueError, match="thresholds"):
        validate_thresholds([])


def test_validate_thresholds_rejects_values_outside_unit_interval():
    with pytest.raises(ValueError, match="0.0 and 1.0"):
        validate_thresholds([0.1, 1.5])


def test_validate_thresholds_sorts_unique_values():
    assert validate_thresholds([0.25, 0.001, 0.25]) == [0.001, 0.25]
