"""Bounded records over ordinary sequences or indexed domains."""

from domainlib.domain import Domain, SequenceDomain
from domainlib.dataset import BatchedDataset
from domainlib.registry import ClassRegistry


class RecordDataset[I](BatchedDataset[int, I, I]):
    def __init__(self, records, **kwargs):
        super().__init__(
            records
            if isinstance(records, Domain)
            else SequenceDomain(records),
            **kwargs,
        )

    def _get_dataset_len(self):
        return len(self.domain)

    def _get_batch_for_item(self, item_index):
        return item_index, 0

    def _process_batch_data(self, batch_data, batch_index):
        return [
            self.pre_transform(batch_data)
            if self.pre_transform
            else batch_data
        ]

    def _process_item_data(self, item_data, item_index):
        return (
            self.post_transform(item_data)
            if self.post_transform
            else item_data
        )


dataset_map = ClassRegistry("domainlib.datasets", BatchedDataset, {})
