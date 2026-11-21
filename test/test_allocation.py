import pytest

from domainlib.utils.allocation import allocate_counts


def test_largest_remainder_keeps_index_order_on_ties():
    assert allocate_counts(3, [0.6, 0.2, 0.2]) == [2, 1, 0]
    assert allocate_counts(3, [0.5, 0.25, 0.25, 0], require_each=True) == [
        1,
        1,
        1,
        0,
    ]


def test_require_each_rejects_an_empty_positive_fraction():
    with pytest.raises(ValueError, match="empty"):
        allocate_counts(3, [0.6, 0.2, 0.2], require_each=True)
