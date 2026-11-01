import pytest

from domainlib.utils.allocation import allocate_counts


def test_small_allocation_rejected_without_reweighting():
    with pytest.raises(ValueError, match="empty"):
        allocate_counts(2, [0.625, 0.1875, 0.1875], require_each=True)
    assert allocate_counts(96, [0.125, 0.125, 0.25, 0.5]) == [12, 12, 24, 48]
