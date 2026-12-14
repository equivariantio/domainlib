import random
from typing import NamedTuple
from pathlib import Path
from collections import Counter
from unittest.mock import Mock

import torch
import pytest

from domainlib.domain import SequenceDomain
from domainlib.dataset import (
    BatchedSubset,
    HeterogeneousDataset,
    CompositeBatchedDataset,
)
from domainlib.datasets import RecordDataset
from domainlib.domains.disk import DiskDomain
from domainlib.datasets.disk import DiskDataset


def test_stratified_split_partitions_a_view_and_is_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = RecordDataset(
        [
            {"regime": torch.tensor(regime), "id": index}
            for index, regime in enumerate([0] * 4 + [1] * 8 + [2] * 2)
        ]
    )
    selected = list(reversed(range(12)))
    dataset.indices = selected

    def split():
        rng = random.Random(7)
        monkeypatch.setattr(random, "shuffle", rng.shuffle)
        return dataset.split(
            [0.5, 0.25, 0.25],
            by_attr=[lambda row: row["regime"].item(), None],
            require_each=True,
        )

    splits = split()
    indices = [index for subset in splits for index in subset.indices]
    assert sorted(indices) == sorted(selected)
    assert dataset.indices == selected
    for subset, counts in zip(
        splits, ({0: 2, 1: 4}, {0: 1, 1: 2}, {0: 1, 1: 2}), strict=True
    ):
        assert (
            Counter(item["regime"].item() for item in subset.items()) == counts
        )
        assert [item["id"] for item in subset.items()] == subset.indices
    assert [subset.indices for subset in splits] == [
        subset.indices for subset in split()
    ]


def test_grouped_split_keeps_related_records_together() -> None:
    dataset = RecordDataset(
        [{"clip": clip, "id": index} for index, clip in enumerate("ababc")]
    )
    dataset.indices = [3, 2, 1, 0]
    first, second = dataset.split(
        [0.5, 0.5], by_attr="clip", shuffle_strata=False
    )
    assert [item["id"] for item in first] == [3, 1]
    assert [item["id"] for item in second] == [2, 0]
    assert dataset.indices == [3, 2, 1, 0]


def test_stratify_by_splits_each_named_stratum() -> None:
    dataset = RecordDataset(
        [{"site": site, "id": i} for i, site in enumerate("aaaabbbb")]
    )

    first, second = dataset.split(
        [0.5, 0.5], stratify_by="site", require_each=True, shuffle_strata=False
    )

    assert sorted(first.indices) == [0, 1, 4, 5]
    assert sorted(second.indices) == [2, 3, 6, 7]


def test_record_cache_keeps_only_the_pre_transform() -> None:
    before_cache = Mock(side_effect=lambda value: value * 10)
    on_access = Mock(side_effect=lambda value: value + 1)
    dataset = RecordDataset(
        [2, 5],
        pre_transform=before_cache,
        post_transform=on_access,
        batch_cache_limit=1,
    )
    assert next(dataset.items()) == 20
    assert dataset[0] == dataset[0] == 21
    before_cache.assert_called_once_with(2)
    assert on_access.call_count == 2

    assert dataset[1] == 51
    assert dataset[0] == 21
    assert [call.args for call in before_cache.call_args_list] == [
        (2,),
        (5,),
        (2,),
    ]


def test_heterogeneous_batches_keep_item_order_across_empty_batches() -> None:
    class Numbers(HeterogeneousDataset[int, list[int], int]):
        def _process_batch_data(
            self, batch_data: list[int], batch_index: int
        ) -> list[int]:
            return batch_data

        def _process_item_data(self, item_data: int, item_index: int) -> int:
            return item_data

    dataset = Numbers(
        SequenceDomain([[10], [20, 30], [], [40, 50]]), num_workers=2
    )
    assert list(dataset) == [10, 20, 30, 40, 50]
    dataset.indices = [3, 1]
    assert list(dataset) == [40, 20]


def test_disk_dataset_reads_only_selected_file_types(tmp_path: Path) -> None:
    class Record(NamedTuple):
        value: int

    class Numbers(DiskDataset[Record]):
        def _process_batch_data(
            self, batch_data: bytes, batch_index: int
        ) -> list[Record]:
            return [Record(int(field)) for field in batch_data.split()]

        def _process_item_data(
            self, item_data: Record, item_index: int
        ) -> Record:
            return item_data

    (tmp_path / "a.bin").write_bytes(b"1 2")
    (tmp_path / "b.bin").write_bytes(b"3 4")
    (tmp_path / "notes.txt").write_text("ignored")
    (tmp_path / "nested.bin").mkdir()
    dataset = Numbers(DiskDomain(tmp_path, extensions=[".bin"]))

    assert len(dataset) == 4
    assert sorted(record.value for record in dataset) == [1, 2, 3, 4]


def test_nested_subset_uses_parent_positions_and_transforms() -> None:
    dataset = RecordDataset([2, 5, 8], post_transform=lambda value: value * 10)
    dataset.indices = [2, 0, 1]
    subset = BatchedSubset(dataset, [2, 0])
    nested = BatchedSubset(subset, [1])

    assert list(subset.items()) == [5, 8]
    assert list(subset) == [50, 80]
    assert nested[0] == 80
    assert dataset.indices == [2, 0, 1]


def test_composite_view_respects_child_indices_and_transforms() -> None:
    first = RecordDataset([1, 2, 3], post_transform=lambda value: value * 10)
    first.indices = [2, 0]
    second = RecordDataset([4, 5], post_transform=lambda value: -value)
    composite = CompositeBatchedDataset([first, RecordDataset([]), second])

    assert list(composite.items()) == [3, 1, 4, 5]
    assert list(composite) == [30, 10, -4, -5]
    composite.indices = [3, 0, 2]
    assert list(composite) == [-5, 30, -4]
    assert list(first) == [30, 10]
    assert list(second) == [-4, -5]


def test_balance_uses_nested_tensor_strata_inside_existing_view() -> None:
    dataset = RecordDataset(
        [
            {"site": site, "regime": torch.tensor(regime), "id": index}
            for index, (site, regime) in enumerate(
                [
                    ("a", 0),
                    ("a", 0),
                    ("a", 1),
                    ("b", 0),
                    ("b", 1),
                    ("b", 1),
                    ("a", 2),
                ]
            )
        ]
    )
    dataset.indices = [5, 1, 3, 0, 2, 4]

    dataset.balance(
        by_attr=["site", lambda row: row["regime"].item()],
        shuffle_strata=False,
    )

    assert [record["id"] for record in dataset] == [5, 3, 1, 2]
